import copy
import os
import numpy as np
import torch


from human_3d.ROMP.src.core.base import (
    Base,
    config,
    args,
    Visualizer,
    pickle,
    constants,
    convert_cam_to_3d_trans,
    img_preprocess,
    cv2,
    get_video_bn,
    save_meshes,
)

from human_3d.ROMP.src.lib.utils.demo_utils import OpenCVCapture, frames2video

# os.chdir('ROMP/src/')
# from test import *


class human3d(Base):
    def __init__(self, config_path=None, romp_visualizer=False):
        if config_path is not None:
            config.configs_yml = config_path
            config.update_args(args=args, configs_yml=config_path)
        super(human3d, self).__init__()
        self.save_mesh = False
        self._build_model_()
        self.visualize = romp_visualizer
        self._prepare_modules_()
        self.frame_id = 0
        self.outputs = None
        self.frames_zed = []
        self.frames_3d = []
        self.frame_3d = None
        self.romp_img = None

    def _prepare_modules_(self):
        self.model.eval()
        self.demo_dir = os.path.join(config.project_dir, "demo")
        self.vis_size = [1024, 1024, 3]  # [1920,1080]
        if not args.webcam and "-1" not in self.gpu and self.visualize:
            self.visualizer = Visualizer(
                resolution=self.vis_size, input_size=self.input_size, with_renderer=True
            )
        else:
            self.save_visualization_on_img = False
        if self.save_mesh:
            self.smpl_faces = pickle.load(
                open(
                    os.path.join(args.smpl_model_path, "smpl", "SMPL_NEUTRAL.pkl"), "rb"
                ),
                encoding="latin1",
            )["f"]
        print("Initialization finished!")

    def reorganize_results(
        self, outputs, img_paths, reorganize_idx, test_save_dir=None
    ):
        results = {}
        cam_results = outputs["params"]["cam"].detach().cpu().numpy().astype(np.float16)
        smpl_pose_results = (
            torch.cat(
                [outputs["params"]["global_orient"], outputs["params"]["body_pose"]], 1
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float16)
        )
        smpl_shape_results = (
            outputs["params"]["betas"].detach().cpu().numpy().astype(np.float16)
        )
        joints_54 = outputs["j3d"].detach().cpu().numpy().astype(np.float16)
        kp3d_smpl24_results = (
            outputs["joints_smpl24"].detach().cpu().numpy().astype(np.float16)
        )
        kp3d_spin24_results = joints_54[
            :, constants.joint_mapping(constants.SMPL_ALL_54, constants.SPIN_24)
        ]
        kp3d_op25_results = joints_54[
            :, constants.joint_mapping(constants.SMPL_ALL_54, constants.OpenPose_25)
        ]
        verts_results = outputs["verts"].detach().cpu().numpy().astype(np.float16)
        pj2d_results = outputs["pj2d"].detach().cpu().numpy().astype(np.float16)

        vids_org = np.unique(reorganize_idx)
        for idx, vid in enumerate(vids_org):
            verts_vids = np.where(reorganize_idx == vid)[0]
            img_path = img_paths[verts_vids[0]]
            results[img_path] = [{} for idx in range(len(verts_vids))]
            for subject_idx, batch_idx in enumerate(verts_vids):
                results[img_path][subject_idx]["cam"] = cam_results[batch_idx]
                results[img_path][subject_idx]["pose"] = smpl_pose_results[batch_idx]
                results[img_path][subject_idx]["betas"] = smpl_shape_results[batch_idx]
                results[img_path][subject_idx]["j3d_smpl24"] = kp3d_smpl24_results[
                    batch_idx
                ]
                results[img_path][subject_idx]["j3d_spin24"] = kp3d_spin24_results[
                    batch_idx
                ]
                results[img_path][subject_idx]["j3d_op25"] = kp3d_op25_results[
                    batch_idx
                ]
                results[img_path][subject_idx]["verts"] = verts_results[batch_idx]
                results[img_path][subject_idx]["pj2d"] = pj2d_results[batch_idx]
                results[img_path][subject_idx]["trans"] = convert_cam_to_3d_trans(
                    cam_results[batch_idx]
                )

        if test_save_dir is not None:
            for img_path, result_dict in results.items():
                name = (
                    (test_save_dir + "/{}".format(os.path.basename(img_path)))
                    .replace(".jpg", ".npz")
                    .replace(".png", ".npz")
                )
                np.savez(name, results=result_dict)
        return results

    def single_image_forward(self, image):
        meta_data = img_preprocess(
            image, "0", input_size=args.input_size, single_img_input=True
        )
        if "-1" not in self.gpu:
            meta_data["image"] = meta_data["image"].cuda()
        outputs = self.net_forward(meta_data, cfg=self.demo_cfg)
        return outputs

    def process_frame(self, frame):
        with torch.no_grad():
            self.outputs = self.single_image_forward(frame)
        outputs = copy.deepcopy(self.outputs)

        frame_output = outputs["params"]
        frame_output.update(
            {
                "verts": outputs["verts"].detach().cpu().numpy().squeeze(),
                "verts_camed": outputs["verts_camed"].detach().cpu().numpy().squeeze(),
                "pj2d": outputs["pj2d"].detach().cpu().numpy().squeeze(),
                "joints_3d": outputs["j3d"].detach().cpu().numpy().squeeze(),
            }
        )
        frame_output["cam"] = frame_output["cam"].detach().cpu().numpy().squeeze()
        frame_output["global_orient"] = (
            frame_output["global_orient"].detach().cpu().numpy().squeeze()
        )
        frame_output["body_pose"] = (
            frame_output["body_pose"].detach().cpu().numpy().squeeze()
        )
        frame_output["betas"] = frame_output["betas"].detach().cpu().numpy().squeeze()
        self.frame_id += 1
        if frame_output["cam"].ndim < 2:
            for key in [
                "cam",
                "global_orient",
                "body_pose",
                "betas",
                "verts",
                "verts_camed",
                "pj2d",
                "joints_3d",
            ]:
                frame_output[key] = np.expand_dims(frame_output[key], axis=0)
        self.romp_img = (
            self.outputs["meta_data"]["image_org"].cpu()[0].numpy().astype(np.uint8)
        )
        return frame_output

    def romp_rendering(self):
        self.outputs["reorganize_idx"] = torch.zeros(
            len(self.outputs["params"]["cam"]), dtype=torch.int64, device="cuda"
        )
        # metadata = self.outputs["meta_data"]

        vis_dict = {"image_org": self.outputs["meta_data"]["image_org"].cpu()}
        # vis_dict = {"image_org": self.romp_img}
        vis_eval_results, render_img, imgs = self.visualizer.visulize_result_onorg(
            self.outputs["verts"],
            self.outputs["verts_camed"],
            vis_dict,
            reorganize_idx=self.outputs["reorganize_idx"].cpu().numpy(),
        )
        # Display the resulting frame
        vis_eval_results[0] = cv2.cvtColor(vis_eval_results[0], cv2.COLOR_RGB2BGR)
        # img = imgs[0]
        r_img = render_img[0]
        self.frame_3d = r_img

    def display_output(self, romp_render=True, romp_img=True):
        # for i in range(len(self.outputs["params"]["cam"])):
        #     x = int(((self.outputs["params"]["cam"][i][1] + 1) / 2) * 1024)
        #     y = int(((self.outputs["params"]["cam"][i][2] + 1) / 2) * 1024)
        #     r_img = cv2.drawMarker(
        #         r_img,
        #         (x, y),
        #         (0, 0, 255),
        #         markerType=cv2.MARKER_CROSS,
        #         markerSize=10,
        #         thickness=2,
        #         line_type=cv2.LINE_AA,
        #     )

        for i in range(len(self.outputs["pj2d"])):
            x = int(((self.outputs["pj2d"][i][6][0] + 1) / 2) * 1024)
            y = int(((self.outputs["pj2d"][i][6][1] + 1) / 2) * 1024)
            self.frame_3d = cv2.drawMarker(
                self.frame_3d,
                (x, y),
                (0, 0, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=10,
                thickness=2,
                line_type=cv2.LINE_AA,
            )

        for o in range(len(self.outputs["params"]["cam"])):
            for i in [6]:  # in range(24):  # spine 2 point
                xy = self.outputs["pj2d"][o][i]
                x = int(((xy[0] + 1) / 2) * 1024)
                y = int(((xy[1] + 1) / 2) * 1024)
                self.romp_img = cv2.drawMarker(
                    self.romp_img,
                    (x, y),
                    (0, 0, 255),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=5,
                    thickness=2,
                    line_type=cv2.LINE_AA,
                )
        if romp_render:
            cv2.imshow("Frame2", self.frame_3d)
            cv2.waitKey(1)
        if romp_img:
            cv2.imshow("Frame1", self.romp_img)
            cv2.waitKey(1)
        # self.append_frames(img, r_img)

    def append_frames(self, frame_zed, frame_3d):
        self.frames_zed.append(frame_zed)
        self.frames_3d.append(frame_3d)

    def get_3d_frame(self):
        return self.frame_3d

    def process_video(self, video_file_path=None):

        # from utils.demo_utils import OpenCVCapture, frames2video

        capture = OpenCVCapture(video_file_path)
        video_length = int(capture.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_basename = get_video_bn(video_file_path)
        print("Processing {}, saving to {}".format(video_file_path, self.output_dir))
        os.makedirs(self.output_dir, exist_ok=True)
        if not os.path.isdir(self.output_dir):
            self.output_dir = video_file_path.replace(
                os.path.basename(video_file_path), ""
            )

        results, result_frames = {}, []
        # output_ = {}
        window = []

        global_orient0 = []
        global_orient1 = []
        global_orient2 = []
        save_output = []
        for frame_id in range(50):  # (video_length):
            try:
                if frame_id < 2:
                    print("Processing video {}/{}".format(frame_id, video_length))
                    frame = capture.read()
                    with torch.no_grad():
                        outputs = self.single_image_forward(frame)
                    #############

                    window_size = 3
                    metadata = outputs["meta_data"]
                    if frame_id < window_size:
                        window.append(metadata)
                    else:
                        window.append(metadata)
                        window = window[1:]
                    continue
                elif frame_id >= 3:
                    print("Processing video {}/{}".format(frame_id, video_length))
                    frame = capture.read()
                    with torch.no_grad():
                        outputs = self.single_image_forward(frame)
                    #############

                    window_size = 3
                    outputs["reorganize_idx"] = torch.zeros(
                        len(outputs["params"]["cam"]), dtype=torch.int64, device="cuda"
                    )
                    metadata = outputs["meta_data"]
                    if frame_id < window_size:
                        window.append(metadata)
                    else:
                        window.append(metadata)
                        window = window[1:]

                    outputs["meta_data"] = window[0]

                    ##############
                    vis_dict = {"image_org": outputs["meta_data"]["image_org"].cpu()}
                    img_paths = [str(frame_id) for _ in range(1)]
                    # outputtt = {str(frame_id): outputs}
                    # output_.update(outputtt)
                    single_batch_results = self.reorganize_results(
                        outputs, img_paths, outputs["reorganize_idx"].cpu().numpy()
                    )
                    results.update(single_batch_results)
                    vis_eval_results = self.visualizer.visulize_result_onorg(
                        outputs["verts"],
                        outputs["verts_camed"],
                        vis_dict,
                        reorganize_idx=outputs["reorganize_idx"].cpu().numpy(),
                    )
                    result_frames.append(vis_eval_results[0])
                    outputs["meta_data"]["imgpath"] = img_paths
                    if self.save_mesh:
                        save_meshes(
                            outputs["reorganize_idx"].cpu().numpy(),
                            outputs,
                            self.output_dir,
                            self.smpl_faces,
                        )
                    global_orient0.append(results[str(frame_id)][0]["pose"][0])
                    global_orient1.append(results[str(frame_id)][0]["pose"][1])
                    global_orient2.append(results[str(frame_id)][0]["pose"][2])

                    save_output_frame = outputs["params"]
                    save_output_frame.update(
                        {
                            "verts": outputs["verts"],
                            "verts_camed": outputs["verts_camed"],
                        }
                    )

                    save_output_frame["cam"] = (
                        save_output_frame["cam"].detach().cpu().numpy().squeeze()
                    )
                    save_output_frame["global_orient"] = (
                        save_output_frame["global_orient"]
                        .detach()
                        .cpu()
                        .numpy()
                        .squeeze()
                    )
                    save_output_frame["body_pose"] = (
                        save_output_frame["body_pose"].detach().cpu().numpy().squeeze()
                    )
                    save_output_frame["betas"] = (
                        save_output_frame["betas"].detach().cpu().numpy().squeeze()
                    )
                    # save_output_frame.pop('full_pose')
                    save_output_frame["verts"] = (
                        save_output_frame["verts"].detach().cpu().numpy().squeeze()
                    )
                    save_output_frame["verts_camed"] = (
                        save_output_frame["verts_camed"]
                        .detach()
                        .cpu()
                        .numpy()
                        .squeeze()
                    )

                    print(save_output_frame["id"])
                    save_output.append(save_output_frame)
                # Display the resulting frame
                # plt.imshow(vis_eval_results[0])
                # cv2.imshow('Frame', vis_eval_results[0])
                # #
                # # # Press Q on keyboard to  exit
                # if cv2.waitKey(25) & 0xFF == ord('q'):
                #     break
                # plt.show()
            except Exception as e:
                print(e)
                print("Skipped {}/{}".format(frame_id, video_length))
                pass
        # plt.figure()
        # plt.plot(global_orient0)
        # plt.title("after_conversion_rotvec1")
        # plt.show()
        #
        # plt.figure()
        # plt.plot(global_orient1)
        # plt.title("after_conversion_rotvec2")
        # plt.show()
        #
        # plt.figure()
        # plt.plot(global_orient2)
        # plt.title("after_conversion_rotvec3")
        # plt.show()

        if self.save_dict_results:
            save_dict_path = os.path.join(
                self.output_dir, video_basename + "_results.npz"
            )
            print("Saving parameter results to {}".format(save_dict_path))
            np.savez(save_dict_path, results=results)

        if self.save_video_results:
            video_save_name = os.path.join(
                self.output_dir, video_basename + "_results.mp4"
            )
            print("Writing results to {}".format(video_save_name))
            frames2video(result_frames, video_save_name, fps=args.fps_save)

        save_dict_path = os.path.join(self.output_dir, video_basename + "_output.npz")
        print("Saving parameter output to {}".format(save_dict_path))
        np.savez(save_dict_path, results=save_output)

    # save_dict_path = os.path.join(self.output_dir, video_basename + '_outputs.npz')
    # print('Saving parameter output to {}'.format(save_dict_path))
    # np.savez(save_dict_path, outputs=output_)


def main():
    # import pickle

    save_frame_list = []
    test = human3d(
        config_path="human_3d/ROMP/src/configs/video.yml", romp_visualizer=True
    )
    # test.process_video(args.input_video_path)

    # video_file_path = args.input_video_path
    video_file_path = "svo_data/test_vid_3_c.mp4"
    capture = OpenCVCapture(video_file_path)
    # video_length = int(capture.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # write rendered frames
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        "svo_data/expose_test_romprender.mp4", fourcc, 50, (1024, 1024)
    )

    frame_id = 0
    while True:
        frame = capture.read()
        if frame is not None:
            frame_id += 1
            out = test.process_frame(frame)
            test.romp_rendering()
            save_frame_list.append(out)
            video_writer.write(test.frame_3d)
            test.display_output(romp_render=True, romp_img=True)
            print("frame number ", frame_id)
            print(out["id"])
        else:
            break

    # for frame_id in range(video_length):
    #     frame = capture.read()
    #     out = test.process_frame(frame)
    #     save_frame_list.append(out)
    #     test.display_output(romp_render=False, romp_img=True)
    #     print("frame number ", frame_id)
    #     print(out["id"])

    # with open("autumn.pkl", "wb") as file:
    #     pickle.dump(save_frame_list, file)

    video_writer.release()


if __name__ == "__main__":
    main()
