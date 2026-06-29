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
                def filter(pose__):
                    Combine_list_T = np.transpose(pose__)
                    alldata_smoothed = list()
                    for i in range(len(Combine_list_T)):
                        A = Combine_list_T[i]
                        alldata_smoothed.append((savgol_filter(A, 3, 1)))
                    all_data = np.stack(alldata_smoothed)
                    j = len(alldata_smoothed[0]) // 2
                    center_return = all_data[:, j]
                    return center_return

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

                        # pose.append(smpl_pose_results[0])
                        # shape.append(smpl_shape_results[0])
                        # cam.append(cam_results[0])

                        pose.append(smpl_pose_results)
                        shape.append(smpl_shape_results)
                        cam.append(cam_results)

                    for h in range(len(smpl_shape_results)):
                        pose__ = np.stack(pose)
                        shape__ = np.stack(shape)
                        cam__ = np.stack(cam)

                        pose___ = filter(pose__[:, h, :])
                        shape___ = filter(shape__[:, h, :])
                        cam___ = filter(cam__[:, h, :])

                        # pose__ = pose__.mean(axis=0)
                        # shape__ = shape__.mean(axis=0)
                        # cam__ = cam__.mean(axis=0)

                        # for k in range(len(smpl_shape_results)):
                        smpl_pose_results[h, :] = pose___
                        smpl_shape_results[h, :] = shape___
                        cam_results[h, :] = cam___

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

        ######################### tracker ####################################
        # params = []
        # for i in range(len(params_dict['cam'])):
        #     a = {}
        #     a.update({'cam':params_dict['cam'][i][:]})
        #     a.update({'global_orient':params_dict['global_orient'][i][:]})
        #     a.update({'body_pose':params_dict['body_pose'][i][:]})
        #     a.update({'betas':params_dict['betas'][i][:]})
        #     params.append(a)
        #
        #
        #
        #
        #
        #
        #
        # points = []
        # for i in range(len(params_dict['cam'])):
        #     x = params_dict['cam'][i][1].detach().cpu().numpy()
        #     y = params_dict['cam'][i][2].detach().cpu().numpy()
        #     point = (x,y)
        #     points.append(point)
        #
        #
        #
        #
        #
        # tracked = self.ct.update(points)
        # # track = np.stack(tracked)
        # track = []
        # for i in range(len(tracked.keys())):
        #     track.append(tracked[i][0])
        # track = np.array(track)
        # tx = []
        # for i in range(len(params_dict['cam'])):
        #     tx.append(params_dict['cam'][i][1].detach().cpu().numpy())
        # tx = np.array(tx)
        #
        # if (len(params_dict['cam']) != (len(tracked.keys()))):
        #     print('@@@@@@@@@@')

        # ind = np.zeros(len(params_dict['cam']), dtype=int)
        # for i in range(len(params_dict['cam'])):
        #     for j in range(len(tracked.keys())):
        #         try:
        #             if params_dict['cam'][i][1].detach().cpu().numpy() == tracked[j][0]:
        #                 ind[i] = j
        #         except:
        #             pass
        # print(ind)
        #
        # params_dict_ = params_dict
        # for i in range(len(params_dict['cam'])):
        #     try:
        #         params_dict_['cam'][i, :] = params_dict['cam'][ind[i], :]
        #         params_dict_['global_orient'][i, :] = params_dict['global_orient'][ind[i], :]
        #         params_dict_['body_pose'][i, :] = params_dict['body_pose'][ind[i], :]
        #         params_dict_['betas'][i, :] = params_dict['betas'][ind[i], :]
        #     except:
        #         params_dict_ = params_dict

        # print(len(tracking.keys()))

        # match x,y and rearange on object ID

        ################################ savgol ##########################################
        # self.window.frame_add(params_dict_,meta_data)
        # params_dict = self.window.filter_savgol(params_dict)

        ############### tracker ##############

        ############# tracker end ############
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
