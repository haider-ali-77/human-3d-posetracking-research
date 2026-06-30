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
from utils.centroidtracker import CentroidTracker
from scipy.signal import savgol_filter


class SMPLWrapper(nn.Module):
    def __init__(self):
        class window_filter:
            def __init__(self):
                self.window = []
                self.params_window = []
                self.count = 0

            def frame_add(self, params_dict, metadata, window_size):
                self.window_size = window_size
                if self.count < self.window_size:
                    self.window.append(metadata)
                    self.params_window.append(params_dict)

                else:
                    self.window.append(metadata)
                    self.window = self.window[1:]

                    self.params_window.append(params_dict)
                    self.params_window = self.params_window[1:]
                self.count = self.count + 1

            def filter_savgol(self, param_dict):
                def filter(pose__, window_size):
                    Combine_list_T = np.transpose(pose__)
                    alldata_smoothed = list()
                    for i in range(len(Combine_list_T)):
                        A = Combine_list_T[i]
                        alldata_smoothed.append((savgol_filter(A, window_size, 2)))
                    all_data = np.stack(alldata_smoothed)
                    j = len(alldata_smoothed[0]) // 2 + 1
                    center_return = all_data[:, j]
                    return center_return

                pose = []
                shape = []
                cam = []
                ids = []
                if self.count >= self.window_size:
                    for j in range(len(self.window)):
                        # smpl_pose_results = torch.cat([self.params_window[j]['global_orient'], self.params_window[j]['body_pose']],1).detach().cpu().numpy().astype(np.float16)
                        smpl_pose_results = np.concatenate(
                            [
                                self.params_window[j]["global_orient"],
                                self.params_window[j]["body_pose"],
                            ],
                            1,
                        )
                        smpl_shape_results = self.params_window[j][
                            "betas"
                        ]  # .detach().cpu().numpy().astype(np.float16)
                        cam_results = self.params_window[j][
                            "cam"
                        ]  # .detach().cpu().numpy().astype(np.float16)
                        id = self.params_window[j]["id"]

                        pose.append(smpl_pose_results)
                        shape.append(smpl_shape_results)
                        cam.append(cam_results)
                        ids.append(id)

                    cam2 = []
                    pose2 = []
                    betas2 = []
                    id2 = []
                    g_o2 = []

                    for j in range(len(self.params_window[0]["id"])):  # ids
                        id = self.params_window[0]["id"][j]
                        cam1 = [self.params_window[0]["cam"][j]]
                        pose1 = [self.params_window[0]["body_pose"][j]]
                        betas1 = [self.params_window[0]["betas"][j]]
                        g_o1 = [self.params_window[0]["global_orient"][j]]
                        # id1 = [self.params_window[0]['id'][j]]
                        for k in range(1, len(self.params_window)):  # windows
                            for h in range(len(self.params_window[k]["id"])):  # persons
                                if self.params_window[k]["id"][h] == id:
                                    cam1.append(self.params_window[k]["cam"][h])
                                    pose1.append(self.params_window[k]["body_pose"][h])
                                    betas1.append(self.params_window[k]["betas"][h])
                                    g_o1.append(
                                        self.params_window[k]["global_orient"][h]
                                    )
                                    # id1.append(self.params_window[k]['id'][h])
                        # if len(cam1) == len(self.params_window):
                        if len(cam1) == self.window_size:
                            id2.append(id)
                            cam2.append(cam1)
                            betas2.append(betas1)
                            pose2.append(pose1)
                            g_o2.append(g_o1)

                    cam2 = np.stack(cam2)
                    betas2 = np.stack(betas2)
                    pose2 = np.stack(pose2)
                    g_o2 = np.stack(g_o2)

                    pose__ = []
                    shape__ = []
                    cam__ = []
                    g_o__ = []
                    for h in range(len(cam2)):
                        pose__.append(filter(pose2[h, :, :], self.window_size))
                        shape__.append(filter(betas2[h, :, :], self.window_size))
                        cam__.append(filter(cam2[h, :, :], self.window_size))
                        g_o__.append(g_o2[h, self.window_size // 2 + 1, :])

                    for g in range(len(self.params_window[-1]["id"])):
                        if self.params_window[-1]["id"][g] not in id2:
                            id2.append(self.params_window[-1]["id"][g])
                            cam__.append(self.params_window[-1]["cam"][g])
                            shape__.append((self.params_window[-1]["betas"][g]))
                            pose__.append(self.params_window[-1]["body_pose"][g])
                            g_o__.append(self.params_window[-1]["global_orient"][g])

                    cam__ = np.stack(cam__)
                    pose__ = np.stack(pose__)
                    shape__ = np.stack(shape__)
                    g_o__ = np.stack(g_o__)

                    device = torch.device("cuda")
                    # param_dict = param_dict.copy()
                    # param_dict['global_orient'] = torch.Tensor(smpl_pose_results[:,:3]).to(device=device)
                    param_dict["body_pose"] = torch.Tensor(pose__).to(device=device)
                    param_dict["betas"] = torch.Tensor(shape__).to(device=device)
                    param_dict["cam"] = torch.Tensor(cam__).to(device=device)
                    param_dict["global_orient"] = torch.Tensor(g_o__).to(device=device)
                    param_dict.pop("id")

                    return param_dict

                else:
                    device = torch.device("cuda")
                    # param_dict_ = param_dict.copy()
                    param_dict["body_pose"] = torch.Tensor(param_dict["body_pose"]).to(
                        device=device
                    )
                    param_dict["betas"] = torch.Tensor(param_dict["betas"]).to(
                        device=device
                    )
                    param_dict["cam"] = torch.Tensor(param_dict["cam"]).to(
                        device=device
                    )
                    param_dict["global_orient"] = torch.Tensor(
                        param_dict["global_orient"]
                    ).to(device=device)
                    param_dict.pop("id")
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
        self.ct = CentroidTracker()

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

        ##########  tracker ##############

        params = []
        for i in range(len(params_dict["cam"])):
            a = {}
            a.update({"cam": params_dict["cam"][i][:]})
            a.update({"global_orient": params_dict["global_orient"][i][:]})
            a.update({"body_pose": params_dict["body_pose"][i][:]})
            a.update({"betas": params_dict["betas"][i][:]})
            a.update({"id": 0})
            params.append(a)

        params_dict_tracked = self.ct.update(params)

        ############# savgol ####################
        self.window.frame_add(params_dict_tracked, meta_data, 3)
        params_dict = self.window.filter_savgol(params_dict_tracked)

        ############ savgol end ##################
        print("params_dict_tracked ---", len(params_dict_tracked["cam"]))
        print("params_dict -----------", len(params_dict["cam"]))
        # print('params_dict_ ----------', len(params_dict_['cam']))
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
