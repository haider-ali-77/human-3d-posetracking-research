import torch
import torch.nn as nn
import numpy as np

import sys, os

root_dir = os.path.join(os.path.dirname(__file__), "..")
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
import config
from config import args
import constants
import models.smpl as smpl_model
from utils.projection import vertices_kp3d_projection
from utils.rot_6D import rot6D_to_angular

# class window_filter:
#     def __init__(self):
#         window = []
#         params_window = []
#         count = 0
#
#     def frame_add(self, params_dict, metadata):
#         if self.count < 5:
#             self.window.append(metadata)
#             self.params_window.append(params_dict)
#
#         else:
#             self.window.append(metadata)
#             self.window = self.window[1:]
#
#             self.params_window.append(params_dict)
#             self.params_window = self.params_window[1:]
#         self.count = self.count + 1


# def savgol_filter(self):
#     # savgol_filter(A, 5, 2)
#     for i in range(len(self.window)):
#
#
#
#         self.params_dict[i]['params']['global_orient']
#
#         self.params_dict[i]['params']['global_orient']


class SMPLWrapper(nn.Module):
    def __init__(self):
        class window_filter:
            def __init__(self):
                self.window = []
                self.params_window = []
                self.count = 0

            def frame_add(self, params_dict, metadata):
                if self.count < 3:
                    self.window.append(metadata)
                    self.params_window.append(params_dict)

                else:
                    self.window.append(metadata)
                    self.window = self.window[1:]

                    self.params_window.append(params_dict)
                    self.params_window = self.params_window[1:]
                self.count = self.count + 1

            def filter_savgol(self, param_dict):
                pose = []
                shape = []
                cam = []
                if self.count >= 3:
                    for j in range(len(self.window)):

                        smpl_pose_results = (
                            torch.cat(
                                [
                                    self.params_window[j]["global_orient"],
                                    self.params_window[j]["body_pose"],
                                ],
                                1,
                            )
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float16)
                        )
                        smpl_shape_results = (
                            self.params_window[j]["betas"]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float16)
                        )
                        cam_results = (
                            self.params_window[j]["cam"]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float16)
                        )

                        pose.append(smpl_pose_results[0])
                        shape.append(smpl_shape_results[0])
                        cam.append(cam_results[0])

                    pose__ = np.stack(pose)
                    shape__ = np.stack(shape)
                    cam__ = np.stack(cam)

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
                            alldata_smoothed.append((savgol_filter(A, 3, 1)))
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
                    cam__ = filter(cam__)

                    # pose__ = pose__.mean(axis=0)
                    # shape__ = shape__.mean(axis=0)
                    # cam__ = cam__.mean(axis=0)

                    for k in range(len(smpl_shape_results)):
                        smpl_pose_results[k, :] = pose__
                        smpl_shape_results[k, :] = shape__
                        cam_results[k, :] = cam__

                    # param_dict = {}
                    device = torch.device("cuda")
                    # param_dict['global_orient'] = torch.Tensor(smpl_pose_results[:,:3]).to(device=device)
                    param_dict["body_pose"] = torch.Tensor(smpl_pose_results[:, 3:]).to(
                        device=device
                    )
                    param_dict["betas"] = torch.Tensor(smpl_shape_results).to(
                        device=device
                    )
                    param_dict["cam"] = torch.Tensor(cam_results).to(device=device)

                    return param_dict

                else:
                    return param_dict

        super(SMPLWrapper, self).__init__()
        self.smpl_model = smpl_model.create(
            args.smpl_model_path,
            J_reg_extra9_path=args.smpl_J_reg_extra_path,
            J_reg_h36m17_path=args.smpl_J_reg_h37m_path,
            batch_size=args.batch_size,
            model_type="smpl",
            gender="neutral",
            use_face_contour=False,
            ext="npz",
            flat_hand_mean=True,
            use_pca=False,
        )
        if "-1" not in args.gpu:
            self.smpl_model = self.smpl_model.cuda()
        self.part_name = ["cam", "global_orient", "body_pose", "betas"]
        self.part_idx = [
            args.cam_dim,
            args.rot_dim,
            (args.smpl_joint_num - 1) * args.rot_dim,
            10,
        ]
        self.params_num = np.array(self.part_idx).sum()
        self.window = window_filter()

    def forward(self, outputs, meta_data):
        idx_list, params_dict = [0], {}
        for i, (idx, name) in enumerate(zip(self.part_idx, self.part_name)):
            idx_list.append(idx_list[i] + idx)
            params_dict[name] = outputs["params_pred"][
                :, idx_list[i] : idx_list[i + 1]
            ].contiguous()

        if args.Rot_type == "6D":
            params_dict["body_pose"] = rot6D_to_angular(params_dict["body_pose"])
            params_dict["global_orient"] = rot6D_to_angular(
                params_dict["global_orient"]
            )

        N = params_dict["body_pose"].shape[0]
        print(
            "_________________________________________________",
            params_dict["body_pose"].device,
        )
        params_dict["body_pose"] = torch.cat(
            [
                params_dict["body_pose"],
                torch.zeros(N, 6).to(params_dict["body_pose"].device),
            ],
            1,
        )

        self.window.frame_add(params_dict, meta_data)
        params_dict = self.window.filter_savgol(params_dict)

        smpl_outs = self.smpl_model(
            **params_dict, return_verts=True, return_full_pose=True
        )

        outputs.update(
            {
                "params": params_dict,
                "verts": smpl_outs.vertices,
                "j3d": smpl_outs.joints,
                "joints_h36m17": smpl_outs.joints_h36m17,
                "joints_smpl24": smpl_outs.joints_smpl24,
                "poses": smpl_outs.full_pose,
            }
        )

        outputs.update(vertices_kp3d_projection(outputs))

        return outputs
