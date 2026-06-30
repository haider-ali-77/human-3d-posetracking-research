import os

import matplotlib.pyplot as plt
import numpy as np
import torch

print("-------", os.getcwd())
from base import *


class Demo(Base):
    def __init__(self):
        super(Demo, self).__init__()
        self._build_model_()
        self._prepare_modules_()

    def _prepare_modules_(self):
        self.model.eval()
        self.demo_dir = os.path.join(config.project_dir, "demo")
        self.vis_size = [1024, 1024, 3]  # [1920,1080]
        if not args.webcam and "-1" not in self.gpu:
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

    def run(self, image_folder):
        print("Processing {}, saving to {}".format(image_folder, self.output_dir))
        os.makedirs(self.output_dir, exist_ok=True)
        if "-1" not in self.gpu:
            self.visualizer.result_img_dir = self.output_dir
        counter = Time_counter(thresh=1)

        internet_loader = self._create_single_data_loader(
            dataset="internet", train_flag=False, image_folder=image_folder
        )
        counter.start()
        with torch.no_grad():
            for test_iter, meta_data in enumerate(internet_loader):
                outputs = self.net_forward(meta_data, cfg=self.demo_cfg)
                reorganize_idx = outputs["reorganize_idx"].cpu().numpy()
                counter.count()

                if self.save_dict_results:
                    self.reorganize_results(
                        outputs,
                        outputs["meta_data"]["imgpath"],
                        reorganize_idx,
                        self.output_dir,
                    )
                if self.save_visualization_on_img:
                    vis_eval_results = self.visualizer.visulize_result_onorg(
                        outputs["verts"],
                        outputs["verts_camed"],
                        outputs["meta_data"],
                        reorganize_idx,
                        centermaps=outputs["center_map"]
                        if self.save_centermap
                        else None,
                        save_img=True,
                    )  #

                if self.save_mesh:
                    save_meshes(
                        reorganize_idx, outputs, self.output_dir, self.smpl_faces
                    )

                if test_iter % 50 == 0:
                    print(test_iter, "/", len(internet_loader))
                counter.start()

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
                # get the results: np.load('/path/to/person_overlap.npz',allow_pickle=True)['results'][()]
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

    def process_vid_window(self, video_file_path=None):
        import keyboard
        from utils.demo_utils import OpenCVCapture, frames2video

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

        # for frame_id in range(5):
        window = []
        for frame_id in range(video_length):
            if frame_id < 10:
                print("Processing video {}/{}".format(frame_id, video_length))
                frame = capture.read()
                with torch.no_grad():
                    outputs = self.single_image_forward(frame)
                window.append(outputs)

            else:
                # frame_output = {}
                print("Processing video {}/{}".format(frame_id, video_length))
                frame = capture.read()
                with torch.no_grad():
                    outputs = self.single_image_forward(frame)
                window.append(outputs)
                window = window[1:]

                pose = []
                shape = []
                posess = []
                for j in range(len(window)):
                    smpl_pose_results = (
                        torch.cat(
                            [
                                outputs["params"]["global_orient"],
                                outputs["params"]["body_pose"],
                            ],
                            1,
                        )
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float16)
                    )
                    smpl_shape_results = (
                        outputs["params"]["betas"]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float16)
                    )
                    poses = outputs["poses"].detach().cpu().numpy().astype(np.float16)

                    pose.append(smpl_pose_results[0])
                    shape.append(smpl_shape_results[0])
                    posess.append(poses[0])

                pose__ = np.stack(pose)
                shape__ = np.stack(shape)
                posess__ = np.stack(posess)

                ### savgol filter
                # import numpy as np
                from matplotlib import pyplot as plt
                from scipy.signal import savgol_filter

                #
                def filter(pose__):
                    #   results = np.load('test_vid_4_c_results.npz', allow_pickle=True)['results'][()]
                    L = list()
                    #   for i in results.keys():
                    #     A=results[str(i)]
                    #     L.append(A[0]['pose'])
                    #   Combine_list=np.vstack(L)
                    Combine_list_T = np.transpose(pose__)
                    alldata_smoothed = list()
                    for i in range(len(Combine_list_T)):
                        A = Combine_list_T[i]
                        alldata_smoothed.append((savgol_filter(A, 5, 2)))
                    # print(len(alldata_smoothed),len(alldata_smoothed[0]))
                    Less_dimention_signal = list()

                    all_data = np.stack(alldata_smoothed)
                    j = len(alldata_smoothed[0]) // 2
                    # print(j)
                    center_return = all_data[:, j]
                    # print('..')
                    return center_return

                pose__ = filter(pose__)
                shape__ = filter(shape__)
                posess__ = filter(posess__)

                ### mean
                # pose__ = pose__.mean(axis=0)
                # shape__ = shape__.mean(axis=0)
                # posess__ = posess__.mean(axis=0)

                for k in range(len(smpl_shape_results)):
                    smpl_pose_results[k, :] = pose__
                    smpl_shape_results[k, :] = shape__
                    poses[k, :] = posess__

                outputs["params"]["global_orient"] = torch.Tensor(
                    smpl_pose_results[:, :3]
                )
                outputs["params"]["body_pose"] = torch.Tensor(smpl_pose_results[:, 3:])
                outputs["params"]["betas"] = torch.Tensor(smpl_shape_results)
                outputs["poses"] = torch.Tensor(poses)

                # outputs['verts'] = torch.add(outputs['verts'], +0.5)
                # outputs['verts_camed'] = torch.add(outputs['verts_camed'], 0.5)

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

        if self.save_video_results:
            video_save_name = os.path.join(
                self.output_dir, video_basename + "_results.mp4"
            )
            print("Writing results to {}".format(video_save_name))
            frames2video(result_frames, video_save_name, fps=args.fps_save)

    def process_videos_debug(self, video_file_path=None):
        from utils.demo_utils import OpenCVCapture, frames2video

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

        for frame_id in range(video_length):
            if frame_id >= 0:

                print("Processing video {}/{}".format(frame_id, video_length))
                frame = capture.read()
                with torch.no_grad():
                    outputs = self.single_image_forward(frame)
                metadata = outputs["meta_data"]

                vis_dict = {"image_org": outputs["meta_data"]["image_org"].cpu()}
                img_paths = [str(frame_id) for _ in range(1)]
                # outputtt = {str(frame_id): outputs}
                # output_.update(outputtt)
                single_batch_results = self.reorganize_results(
                    outputs, img_paths, outputs["reorganize_idx"].cpu().numpy()
                )
                results.update(single_batch_results)
            else:
                frame = capture.read()
                print("Skipping frame {}/{}".format(frame_id, video_length))

    def process_video(self, video_file_path=None):
        import keyboard
        from utils.demo_utils import OpenCVCapture, frames2video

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
        for frame_id in range(video_length):
            try:
                if frame_id < 2:
                    frame_output = {}
                    print("Processing video {}/{}".format(frame_id, video_length))
                    frame = capture.read()
                    with torch.no_grad():
                        outputs = self.single_image_forward(frame)
                    #############

                    count = 0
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

                    count = 0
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

                    z = 1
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
        plt.figure()
        plt.plot(global_orient0)
        plt.title("after_conversion_rotvec1")
        plt.savefig(
            "/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_conversion_rotvec1.png"
        )
        plt.show()

        plt.figure()
        plt.plot(global_orient1)
        plt.title("after_conversion_rotvec2")
        plt.savefig(
            "/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_conversion_rotvec2.png"
        )
        plt.show()

        plt.figure()
        plt.plot(global_orient2)
        plt.title("after_conversion_rotvec3")
        plt.savefig(
            "/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_conversion_rotvec3.png"
        )
        plt.show()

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

    def webcam_run_local(self, video_file_path=None):
        """
        20.9 FPS of forward prop. on 1070Ti
        """
        print("run on local")
        import keyboard
        from utils.demo_utils import OpenCVCapture, Image_Reader

        if "tex" in args.webcam_mesh_color:
            from utils.demo_utils import vedo_visualizer as Visualizer
        else:
            from utils.demo_utils import Open3d_visualizer as Visualizer
        capture = OpenCVCapture(video_file_path)
        visualizer = Visualizer()
        print("Initialization is down")

        # Warm-up
        for i in range(10):
            self.single_image_forward(np.zeros((512, 512, 3)).astype(np.uint8))
        counter = Time_counter(thresh=1)
        while True:
            start_time_perframe = time.time()
            frame = capture.read()
            if frame is None:
                continue

            counter.start()
            with torch.no_grad():
                outputs = self.single_image_forward(frame)
            counter.count()
            counter.fps()

            if outputs is not None and outputs["detection_flag"]:
                # if args.show_single:
                #     verts = outputs['verts'].cpu().numpy()
                #     verts = verts * 50 + np.array([0, 0, 100])
                #     break_flag = visualizer.run(verts[0],frame)
                # else:
                #     verts = outputs['verts_camed'].cpu().numpy()
                #     verts = verts * 50 + np.array([0, 0, 100])
                #     break_flag = visualizer.run_multiperson(verts,frame)
                # if break_flag:
                #     break
                import pyrender
                import trimesh

                vertices = outputs["verts"].cpu.numpy()
                vertex_colors = np.ones([vertices.shape[0], 4]) * [0.3, 0.3, 0.3, 0.8]
                tri_mesh = trimesh.Trimesh(
                    vertices, model.faces, vertex_colors=vertex_colors
                )

                mesh = pyrender.Mesh.from_trimesh(tri_mesh)

                scene = pyrender.Scene()
                scene.add(mesh)

                pyrender.Viewer(scene, use_raymond_lighting=True)

    def webcam_run_remote(self):
        print("run on remote")
        from utils.remote_server_utils import Server_port_receiver

        capture = Server_port_receiver()

        while True:
            frame = capture.receive()
            if isinstance(frame, list):
                continue
            with torch.no_grad():
                outputs = self.single_image_forward(frame)
            if outputs is not None:
                verts = outputs["verts"][0].cpu().numpy()
                verts = verts * 50 + np.array([0, 0, 100])
                capture.send(verts)
            else:
                capture.send(["failed"])

        def process_frame(self, frame):
            with torch.no_grad():
                outputs = self.single_image_forward(frame)
            frame_output = outputs["params"]
            frame_output.update(
                {
                    {
                        "verts": outputs["verts"].detach().cpu().numpy().squeeze(),
                        "verts_camed": outputs["verts_camed"]
                        .detach()
                        .cpu()
                        .numpy()
                        .squeeze(),
                    }
                }
            )
            frame_output["cam"] = frame_output["cam"].detach().cpu().numpy().squeeze()
            frame_output["global_orient"] = (
                frame_output["global_orient"].detach().cpu().numpy().squeeze()
            )
            frame_output["body_pose"] = (
                frame_output["body_pose"].detach().cpu().numpy().squeeze()
            )
            frame_output["betas"] = (
                frame_output["betas"].detach().cpu().numpy().squeeze()
            )
            self.frame_id += 1
            return frame_output


class Time_counter:
    def __init__(self, thresh=0.1):
        self.thresh = thresh
        self.runtime = 0
        self.frame_num = 0

    def start(self):
        self.start_time = time.time()

    def count(self):
        time_cost = time.time() - self.start_time
        if time_cost < self.thresh:
            self.runtime += time_cost
            self.frame_num += 1
        self.start()

    def fps(self):
        print("average per-frame runtime:", self.runtime / self.frame_num)
        print(
            "FPS: {}, not including visualization time. ".format(
                self.frame_num / self.runtime
            )
        )

    def reset(self):
        self.runtime = 0
        self.frame_num = 0


def main():
    print(os.getcwd(), "---------------")
    demo = Demo()
    if args.webcam:
        print("Running the code on webcam demo")
        if args.run_on_remote_server:
            demo.webcam_run_remote()
        else:
            demo.webcam_run_local()
    elif args.video_or_frame:
        print("Running the code on video ", args.input_video_path)
        demo.process_video(args.input_video_path)
    else:
        demo_image_folder = args.demo_image_folder
        if not os.path.exists(demo_image_folder):
            print("Running the code on the demo images")
            demo_image_folder = os.path.join(demo.demo_dir, "images")
        demo.run(demo_image_folder)


if __name__ == "__main__":

    main()
