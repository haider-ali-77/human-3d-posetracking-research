import matplotlib.pyplot as plt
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
import scipy.interpolate as interp
from scipy.spatial.transform import Rotation
import copy


class SMPLWrapper(nn.Module):
    def __init__(self):
        class window_filter:
            def __init__(self):
                self.window = []
                self.params_window = []
                self.global_orient_window = []
                self.count = 0
                self.plota = []
                self.plotb = []
                self.plotc = []
                self.plotd = []

                self.plot0 = []
                self.plot1 = []
                self.plot2 = []
                self.plot3 = []

                self.plotaa = []
                self.plotbb = []
                self.plotcc = []
                self.plotdd = []

                self.plot_smooth = []
                # self.plot3 = []
                # self.global_orient = np.array([0,0,0])

            def plot_after_filter(self, global_orient):
                self.plot_smooth.append(global_orient)

                # print('saving after smooth')
                if self.count >= 2210:
                    plot_smooth = np.stack(self.plot_smooth)
                    for i in range(len(global_orient)):
                        for j in range(3):
                            plt.figure()
                            z = plot_smooth[:, i, j]
                            # print(z)
                            plt.plot(plot_smooth[:, i, j])
                            plt.title("%i_person_after_smooth_%i" % (i, j))
                            plt.savefig(
                                "/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/%i_person_after_smooth_%i.png"
                                % (i, j)
                            )
                            # plt.show()

            def frame_add(self, params_dict, metadata, window_size, polynomial):
                self.window_size = window_size
                self.polynomial = polynomial
                if self.count < self.window_size:
                    self.window.append(metadata)
                    self.params_window.append(copy.deepcopy(params_dict))
                    self.global_orient_window.append(
                        copy.deepcopy(params_dict["global_orient"])
                    )
                else:
                    self.window.append(metadata)
                    self.window = self.window[1:]

                    self.params_window.append(copy.deepcopy(params_dict))
                    self.params_window = self.params_window[1:]

                    self.global_orient_window.append(
                        copy.deepcopy(params_dict["global_orient"])
                    )
                    self.global_orient_window = self.global_orient_window[1:]
                self.count = self.count + 1

            def filter_savgol(self, param_dict, param_length):
                def rm_outlier(data, m=10.0):
                    d = np.abs(data - np.median(data))
                    mdev = np.median(d)
                    s = d / mdev if mdev else 0.0
                    print("s ", s, "\tm ", m)
                    return data[s < m]

                def adjust_size(arr_ref, arr):
                    arr_interp = interp.interp1d(np.arange(arr.size), arr)
                    arr_stretch = arr_interp(np.linspace(0, arr.size - 1, arr_ref.size))
                    return arr_stretch

                def filter(param_val, window_size, polynomial, param="N/A"):
                    if param == "full_pose":
                        z = 1
                    # if param == 'global_orientation':
                    #
                    #     rot = []
                    #     # for i in range(len(param_val)):
                    #         # r = Rotation.from_rotvec(param_val[i, :])
                    #
                    #         # r = r.as_euler('xyz', degrees=True)
                    #         # r = r.as_quat()
                    #         # rot.append(r)#.as_quat())
                    #     # param_val = np.stack(rot)
                    #     # z=1
                    #     aa = np.transpose(aa)
                    Combine_array_T = np.transpose(param_val)

                    alldata_smoothed = list()
                    if param == "global_orientation":
                        # z=1
                        # print('angle_radian: ', Combine_array_T[0, 2])
                        # print('angle_degree: ', aa[0, 2])
                        # self.global_orient[0]

                        #### cos sin smoothing ###
                        rot_sin_sm = []
                        rot_cos_sm = []
                        import math

                        for i in range(len(Combine_array_T)):

                            A = copy.deepcopy(Combine_array_T[i])
                            rot_sin = []
                            rot_cos = []
                            # A_updated = rm_outlier(A, 10)
                            # A_updated = adjust_size(A, A_updated)
                            # if len(A_updated.shape) == 2:
                            #     A_updated = A_updated[0,:]
                            #
                            # A = A_updated
                            for u in range(len(A)):
                                if A[u] < 0:
                                    A[u] = A[u] + 2 * np.pi
                            A = np.unwrap(A, (1.9 * np.pi))
                            for j in range(len(A)):
                                rot_sin.append(math.sin(A[j]))
                                rot_cos.append(math.cos(A[j]))

                            rot_sin_sm.append(savgol_filter(rot_sin, window_size, 2))
                            rot_cos_sm.append(savgol_filter(rot_cos, window_size, 2))

                        rot_sin_sm = np.stack(rot_sin_sm)
                        rot_cos_sm = np.stack(rot_cos_sm)
                        j = len(rot_cos_sm[0]) // 2
                        rot_sin_sm_avg = rot_sin_sm[:, j]
                        rot_cos_sm_avg = rot_cos_sm[:, j]
                        center_return = np.empty(3)
                        for i in range(3):
                            center_return[i] = math.atan2(
                                rot_sin_sm_avg[i], rot_cos_sm_avg[i]
                            )

                        # if center_return[1] < 0:
                        #     center_return[1] = center_return[1] * -1
                        # print(center_return)
                        ### cos sin smoothing end ###

                        # for i in range(len(Combine_array_T)):
                        #     A = copy.deepcopy(Combine_array_T[i])
                        #     print(A)
                        #     A = np.unwrap(A, 180)
                        #     # print(A)
                        #     # alldata_smoothed.append(A)
                        #     alldata_smoothed.append(
                        #         (savgol_filter(A, window_size, polynomial))
                        #     )
                        #
                        # all_data = np.stack(alldata_smoothed)
                        # j = len(alldata_smoothed[0]) // 2
                        # center_return = all_data[:, j]

                        # if
                        # if abs(A[2])>0.5:
                        #     diff = abs(abs(A[2]) - abs(A[1]))
                        #     if diff > 0.09:
                        #         if A[2] < 0:

                        # a.append(np.mean(Combine_array_T[i,:]))

                        # if i >= 0:#not in [0,4,8]:
                        #     # A_updated = rm_outlier(A, 30)
                        #     # A_updated = adjust_size(A, A_updated)
                        #     # if len(A_updated.shape) == 2:
                        #     #     A_updated = A_updated[0,:]
                        #     #
                        #     # A = A_updated
                        #
                        #     # A = np.absolute(A)
                        #     # if A[0] < 0 and A[1] < 0:
                        #     #     A = np.absolute(A)
                        #     #     A = -A
                        #     # elif A[0] > 0 and A[1] > 0:
                        #     #     A = np.absolute(A)
                        #     if i == 0:
                        #         self.plotaa.append(A[-1])
                        #     elif i == 1:
                        #         self.plotbb.append(A[-1])
                        #     elif i == 2:
                        #         self.plotcc.append(A[-1])
                        #     elif i == 3:
                        #         self.plotdd.append(A[-1])
                        #
                        #
                        #     # alldata_smoothed.append((savgol_filter(A, window_size, 1)))
                        # else:
                        #     alldata_smoothed.append(A)

                        # all_data = np.stack(alldata_smoothed)
                        # j = len(alldata_smoothed[0]) // 2
                        # center_return = all_data[:, j]
                        # center_return = np.stack(a)
                        # center_return = Rotation.from_euler('xyz', center_return, degrees=True)
                        self.plot0.append(center_return[0])
                        self.plot1.append(center_return[1])
                        self.plot2.append(center_return[2])
                        # self.plot3.append(center_return[3])
                        # self.plota.append(Combine_array_T[0][-1])
                        # self.plotb.append(Combine_array_T[1][-1])
                        # self.plotc.append(Combine_array_T[2][-1])
                        # self.plotd.append(Combine_array_T[3][-1])
                        # self.plot3.append(center_return[3])
                        # center_return = Rotation.from_quat(center_return)
                        # center_return = center_return.as_rotvec()
                    else:
                        for i in range(len(Combine_array_T)):
                            A = Combine_array_T[i]
                            # A_updated = rm_outlier(A)
                            # A_updated = adjust_size(A, A_updated)
                            # if len(A_updated.shape) == 2:
                            #     A_updated = A_updated[0,:]
                            # A = A_updated
                            if param != "global_orientation":
                                alldata_smoothed.append(
                                    (savgol_filter(A, window_size, polynomial))
                                )
                            # else:
                            #     if i < 4:
                            #         # A_updated = rm_outlier(A, 30)
                            #         # A_updated = adjust_size(A, A_updated)
                            #         # if len(A_updated.shape) == 2:
                            #         #     A_updated = A_updated[0,:]
                            #         #
                            #         # A = A_updated
                            #         alldata_smoothed.append((savgol_filter(A, window_size, polynomial)))
                            #     else:
                            #         # A_updated = rm_outlier(A, 30)
                            #         # A_updated = adjust_size(A, A_updated)
                            #         # if len(A_updated.shape) == 2:
                            #         #     A_updated = A_updated[0, :]
                            #         # A = A_updated
                            #         # # A = A*0
                            #         alldata_smoothed.append(A)

                            # alldata_smoothed
                        all_data = np.stack(alldata_smoothed)
                        j = len(alldata_smoothed[0]) // 2
                        center_return = all_data[:, j]
                        # if param == 'global_orientation':
                        #     center_return[0] = all_data[0][j]
                        #     center_return[1] = all_data[1][len(all_data)-1]
                        #     center_return[2] = all_data[2][len(all_data)-1]

                        # else:
                        #     center_return = all_data[:, j]
                        # if param == 'global_orientation':
                        #     for i in range(len(Combine_array_T)):
                        #         center_return[i] = np.mean(Combine_array_T[i,:])
                        # if param == 'global_orientation':
                        #     center_return = Rotation.from_euler('xyz', center_return, degrees=True)
                        #     center_return = center_return.as_rotvec()
                    return center_return

                # print(self.count)

                params_window = copy.deepcopy(self.params_window)
                pose = []
                shape = []
                cam = []
                ids = []
                full_pose = []
                if self.count >= self.window_size:
                    for j in range(len(self.window)):
                        # smpl_pose_results = torch.cat([params_window[j]['global_orient'], params_window[j]['body_pose']],1).detach().cpu().numpy().astype(np.float16)
                        smpl_pose_results = np.concatenate(
                            [
                                params_window[j]["global_orient"],
                                params_window[j]["body_pose"],
                            ],
                            1,
                        )
                        smpl_shape_results = params_window[j][
                            "betas"
                        ]  # .detach().cpu().numpy().astype(np.float16)
                        cam_results = params_window[j][
                            "cam"
                        ]  # .detach().cpu().numpy().astype(np.float16)
                        id = params_window[j]["id"]
                        full_pose_results = params_window[j]["full_pose"]

                        pose.append(smpl_pose_results)
                        shape.append(smpl_shape_results)
                        cam.append(cam_results)
                        ids.append(id)
                        full_pose.append(full_pose_results)

                    cam2 = []
                    pose2 = []
                    betas2 = []
                    id2 = []
                    g_o2 = []
                    full_pose2 = []

                    for j in range(len(params_window[0]["id"])):  # ids
                        id = params_window[0]["id"][j]
                        cam1 = [
                            params_window[0]["cam"][j]
                        ]  # .detach().cpu().numpy().astype(np.float16)]
                        pose1 = [
                            params_window[0]["body_pose"][j]
                        ]  # .detach().cpu().numpy().astype(np.float16)]
                        betas1 = [
                            params_window[0]["betas"][j]
                        ]  # .detach().cpu().numpy().astype(np.float16)]
                        g_o1 = [
                            params_window[0]["global_orient"][j]
                        ]  # .detach().cpu().numpy().astype(np.float16)]
                        full_pose1 = [params_window[0]["full_pose"][j]]
                        # id1 = [params_window[0]['id'][j]]
                        for k in range(
                            1, self.window_size
                        ):  # [1,2,]:  # range(1,len(params_window)):          # windows
                            for h in range(len(params_window[k]["id"])):  # persons
                                if params_window[k]["id"][h] == id:
                                    cam1.append(
                                        params_window[k]["cam"][h]
                                    )  # .detach().cpu().numpy().astype(np.float16))
                                    pose1.append(
                                        params_window[k]["body_pose"][h]
                                    )  # .detach().cpu().numpy().astype(np.float16))
                                    betas1.append(
                                        params_window[k]["betas"][h]
                                    )  # .detach().cpu().numpy().astype(np.float16))
                                    # if len(cam1) == self.window_size and k == 2:
                                    #     for i in range(self.window_size):
                                    #         if (params_window[1]['global_orient'][h][i] >= 0.1 and params_window[2]['global_orient'][h][i] < 0) or (params_window[1]['global_orient'][h][i] <= -0.1 and params_window[2]['global_orient'][h][i] > 0):
                                    #             print('window 1', params_window[1]['global_orient'][h][i])
                                    #             print('window 2', params_window[2]['global_orient'][h][i])
                                    #             diff = abs(abs(params_window[1]['global_orient'][h][i]) - abs(params_window[2]['global_orient'][h][i]))
                                    #             print('diff', diff)
                                    #             if diff < 0.5:
                                    #                 params_window[2]['global_orient'][h][i] = params_window[2]['global_orient'][h][i] * -1
                                    g_o1.append(
                                        params_window[k]["global_orient"][h]
                                    )  # .detach().cpu().numpy().astype(np.float16))
                                    full_pose1.append(params_window[k]["full_pose"][h])
                                    # id1.append(params_window[k]['id'][h])
                        # if len(cam1) == len(params_window):
                        if len(cam1) == self.window_size:
                            id2.append(id)
                            cam2.append(cam1)
                            betas2.append(betas1)
                            pose2.append(pose1)
                            g_o2.append(g_o1)
                            full_pose2.append(full_pose1)

                    cam2 = np.stack(cam2)
                    betas2 = np.stack(betas2)
                    pose2 = np.stack(pose2)
                    g_o2 = np.stack(g_o2)
                    full_pose2 = np.stack(full_pose2)
                    # aa = cam2[0,:,:]
                    # print(g_o2)
                    pose__ = []
                    shape__ = []
                    cam__ = []
                    g_o__ = []
                    full_pose__ = []
                    apply_filter = 1
                    if apply_filter:
                        for h in range(len(cam2)):
                            cam__.append(
                                filter(cam2[h, :, :], self.window_size, self.polynomial)
                            )
                            pose__.append(
                                filter(
                                    pose2[h, :, :], self.window_size, self.polynomial
                                )
                            )
                            shape__.append(
                                filter(
                                    betas2[h, :, :], self.window_size, self.polynomial
                                )
                            )
                            # for k in range(self.window_size):
                            #     if (g_o2[h, 1, k] >= 0.3 and g_o2[h, 2, k] < 0.3) or (g_o2[h, 1, k] <= 0.3 and g_o2[h, 2, k] > 0.3):
                            #         diff = abs(abs(g_o2[h, 1, k]) - abs(g_o2[h, 2, k]))
                            #         if diff < 0.09:
                            #             g_o2[h, 2, k] = g_o2[h, 2, k] * -1
                            #             self.prev_global_orient = g_o2
                            g_o__.append(
                                filter(
                                    g_o2[h, :, :],
                                    self.window_size,
                                    self.polynomial,
                                    "global_orientation",
                                )
                            )
                            # g_o__.append(g_o2[h, self.window_size // 2 + 1, :])
                            full_pose__.append(
                                filter(
                                    full_pose2[h, :, :],
                                    self.window_size,
                                    5,
                                    "full_pose",
                                )
                            )
                            # full_pose__.append(full_pose2[h, self.window_size // 2 + 1, :])
                    # else:
                    #     for h in range(len(cam2)):
                    #         cam__.append(cam2[h, -1, :])
                    #         pose__.append(pose2[h, -1, :])
                    #         shape__.append(betas2[h, -1, :])
                    #         g_o__.append(g_o2[h, -1, :])

                    # for g in range(len(params_window[-1]["id"])):
                    #     if params_window[-1]["id"][g] not in id2:
                    #         id2.append(params_window[-1]["id"][g])
                    #         cam__.append(
                    #             params_window[-1]["cam"][g]
                    #         )  # .detach().cpu().numpy().astype(np.float16))
                    #         shape__.append(
                    #             params_window[-1]["betas"][g]
                    #         )  # .detach().cpu().numpy().astype(np.float16))
                    #         pose__.append(
                    #             params_window[-1]["body_pose"][g]
                    #         )  # .detach().cpu().numpy().astype(np.float16))
                    #         g_o__.append(
                    #             params_window[-1]["global_orient"][g]
                    #         )  # .detach().cpu().numpy().astype(np.float16))
                    #         full_pose__.append(params_window[-1]['full_pose'][g])

                    ct = 0
                    # print(param_length, len(params_window[-1]["cam"]))
                    # while param_length > len(params_window[-1]['cam']):
                    #     id2.append(params_window[-1]['id'][-1])
                    #     cam__.append(params_window[-1]['cam'][-1].detach().cpu().numpy().astype(np.float16))
                    #     shape__.append(params_window[-1]['betas'][-1].detach().cpu().numpy().astype(np.float16))
                    #     pose__.append(params_window[-1]['body_pose'][-1].detach().cpu().numpy().astype(np.float16))
                    #     g_o__.append(params_window[-1]['global_orient'][-1].detach().cpu().numpy().astype(np.float16))
                    #     ct += 1
                    #     if ct > 3:
                    #         break

                    cam__ = np.stack(cam__)
                    pose__ = np.stack(pose__)
                    shape__ = np.stack(shape__)
                    g_o__ = np.stack(g_o__)
                    full_pose__ = np.stack(full_pose__)

                    device = torch.device("cuda")
                    # param_dict = param_dict.copy()
                    # param_dict['global_orient'] = torch.Tensor(smpl_pose_results[:,:3]).to(device=device)
                    # param_dict['body_pose'] = torch.Tensor(pose__).to(device=device)
                    # param_dict['betas'] = torch.Tensor(shape__).to(device=device)
                    # param_dict['cam'] = torch.Tensor(cam__).to(device=device)
                    # param_dict['global_orient'] = torch.Tensor(g_o__).to(device=device)
                    # param_dict.pop('id')

                    param_dict["body_pose"] = pose__
                    param_dict["betas"] = shape__
                    param_dict["cam"] = cam__
                    param_dict["global_orient"] = g_o__
                    param_dict["full_pose__"] = full_pose__
                    self.plot_after_filter(param_dict["global_orient"])
                    # print(param_dict['global_orient'])
                    # if self.count == 221:
                    #
                    # print('saving after outlier')
                    # plt.figure()
                    # plt.plot(self.plotaa)
                    # plt.title('after_outlier1')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_outlier1.png")
                    # # plt.show()
                    # plt.figure()
                    # plt.plot(self.plotbb)
                    # plt.title('after_outlier2')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_outlier2.png")
                    # # plt.show()
                    # plt.figure()
                    # plt.plot(self.plotcc)
                    # plt.title('after_outlier3')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_outlier3.png")
                    # # plt.show()
                    # plt.figure()
                    # plt.plot(self.plotdd)
                    # plt.title('after_outlier4')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_outlier4.png")
                    # # plt.show()
                    #
                    # print('saving after conversion')
                    # plt.figure()
                    # plt.plot(self.plota)
                    # plt.title('after_conersion1')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_conersion1.png")
                    # # plt.show()
                    # plt.figure()
                    # plt.plot(self.plotb)
                    # plt.title('after_conersion2')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_conersion2.png")
                    # # plt.show()
                    # plt.figure()
                    # plt.plot(self.plotc)
                    # plt.title('after_conersion3')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_conersion3.png")
                    # # plt.show()
                    # plt.figure()
                    # plt.plot(self.plotd)
                    # plt.title('after_conersion4')
                    # plt.savefig("/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/after_conersion4.png")
                    # # plt.show()

                    # plt.figure()
                    # plt.plot(self.plot3)
                    # plt.title('quat4')
                    # plt.show()
                    # print(g_o2)
                    return param_dict

                else:
                    device = torch.device("cuda")
                    # param_dict_ = param_dict.copy()
                    # param_dict['body_pose'] = torch.Tensor(param_dict['body_pose']).to(device=device)
                    # param_dict['betas'] = torch.Tensor(param_dict['betas']).to(device=device)
                    # param_dict['cam'] = torch.Tensor(param_dict['cam']).to(device=device)
                    # param_dict['global_orient'] = torch.Tensor(param_dict['global_orient']).to(device=device)
                    # param_dict.pop('id')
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

        self.plot_raw1 = []
        self.plot_raw2 = []
        self.plot_raw3 = []

    def forward(self, outputs, meta_data):
        print("_________________________________________________")

        def batch_rodrigues(rot_vecs, epsilon=1e-8, dtype=torch.float32):
            """Calculates the rotation matrices for a batch of rotation vectors
            Parameters
            ----------
            rot_vecs: torch.tensor Nx3
                array of N axis-angle vectors
            Returns
            -------
            R: torch.tensor Nx3x3
                The rotation matrices for the given axis-angle parameters
            """

            batch_size = rot_vecs.shape[0]
            device = rot_vecs.device

            angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
            rot_dir = rot_vecs / angle

            cos = torch.unsqueeze(torch.cos(angle), dim=1)
            sin = torch.unsqueeze(torch.sin(angle), dim=1)

            # Bx1 arrays
            rx, ry, rz = torch.split(rot_dir, 1, dim=1)
            K = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device)

            zeros = torch.zeros((batch_size, 1), dtype=dtype, device=device)
            K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1).view(
                (batch_size, 3, 3)
            )

            ident = torch.eye(3, dtype=dtype, device=device).unsqueeze(dim=0)
            rot_mat = ident + sin * K + (1 - cos) * torch.bmm(K, K)
            return rot_mat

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

        params_dict["body_pose"] = torch.cat(
            [
                params_dict["body_pose"],
                torch.zeros(N, 6).to(params_dict["body_pose"].device),
            ],
            1,
        )
        # print("params_dict -----------", len(params_dict["cam"]))

        ##################################
        params_dict.update(
            {
                "full_pose": torch.cat(
                    [params_dict["global_orient"], params_dict["body_pose"]], dim=1
                )
            }
        )
        params_dict["full_pose"] = batch_rodrigues(
            params_dict["full_pose"].view(-1, 3), dtype=torch.float32
        ).view([len(params_dict["cam"]), -1, 9])
        # print(Rotation.from_matrix(params_dict['full_pose'][0][0][:].view(3,3).detach().cpu().numpy().astype(np.float16)).as_euler('xyz', degrees=True))
        # print(Rotation.from_matrix(params_dict['full_pose'][0][0][:].view(3,3).detach().cpu().numpy().astype(np.float16)).as_euler('xyz', degrees=True) )

        ##########  tracker ##############
        # print(self.window.global_orient_window)
        # print('---- raw ----')
        # print(params_dict['full_pose'][0][0][:])

        # params = []
        # global_orient = np.empty([len(params_dict['global_orient']),3])
        # for i in range(len(params_dict["cam"])):
        #     self.plot_raw1.append(params_dict["global_orient"][i][0].detach().cpu().numpy().astype(np.float16))
        #     self.plot_raw2.append(params_dict["global_orient"][i][1].detach().cpu().numpy().astype(np.float16))
        #     self.plot_raw3.append(params_dict["global_orient"][i][2].detach().cpu().numpy().astype(np.float16))
        #     # z = np.resize(Rotation.from_rotvec(params_dict["global_orient"][i][:].detach().cpu().numpy().astype(np.float16)).as_matrix(), (9))
        #     global_orient[i][:] = Rotation.from_rotvec(params_dict["global_orient"][i][:].detach().cpu().numpy().astype(np.float16)).as_euler('xyz')
        #     # global_orient[i][:] = params_dict["global_orient"][i][:].detach().cpu().numpy().astype(np.float16)
        #     # global_orient[i][:] = np.resize(Rotation.from_rotvec(params_dict["global_orient"][i][:].detach().cpu().numpy().astype(np.float16)).as_matrix(), (9))
        #     a = {}
        #     a.update({"cam": params_dict["cam"][i][:]})
        #     a.update({"global_orient": global_orient[i][:]})
        #     a.update({"body_pose": params_dict["body_pose"][i][:]})
        #     a.update({"betas": params_dict["betas"][i][:]})
        #     a.update({"id": 0})
        #     a.update({'full_pose': params_dict['full_pose'][i][:][:]})
        #     params.append(a)
        # print('window count', self.window.count)
        if self.window.count >= 1160:
            print("saving raw")
            plt.figure()
            plt.plot(self.plot_raw1)
            plt.title("raw1")
            plt.savefig(
                "/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/raw1.png"
            )
            # plt.show()
            plt.figure()
            plt.plot(self.plot_raw2)
            plt.title("raw2")
            plt.savefig(
                "/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/raw2.png"
            )
            # plt.show()
            plt.figure()
            plt.plot(self.plot_raw3)
            plt.title("raw3")
            plt.savefig(
                "/home/ahmed/3denv/test_vids_3d/downloaded_test_videos_resuts/girl_plots/raw3.png"
            )
            # plt.show()

        params_dict__, param_length = self.ct.update(params_dict)
        # print(params_dict__['global_orient'])

        # print('---- after tracker ----')
        # print(params_dict__['full_pose'][0][:9])
        ############# savgol ####################

        # if
        # print('000-------- ', self.window.params_window['global_orient'])
        self.window.frame_add(params_dict__, meta_data, 7, 1)

        # print('---- after filter ----')
        # print(params_dict__['full_pose'][0][:9])
        # print('111-------- ', self.window.params_window)
        params_dict_ = self.window.filter_savgol(params_dict__, param_length)
        # print('222-------- ', self.window.params_window)
        ############ savgol end ##################
        # print('params_dict_tracked ---', len(params_dict_tracked['cam']))
        ############ rotation transform ##########
        pp = params_dict_.copy()
        global_orient = np.empty([len(pp["global_orient"]), 3])
        for i in range(len(pp["cam"])):
            temp = np.resize(pp["global_orient"][i][:], (3, 3))
            # print('- - - - - - - - - - - - - - ')

            # print('- - - - - - - - - - - - - - ')
            global_orient[i][:] = Rotation.from_euler(
                "xyz", pp["global_orient"][i][:]
            ).as_rotvec()
        pp["global_orient"] = global_orient

        print(pp["global_orient"] * 180 / np.pi)

        ############ convert to tensor ###########
        device = torch.device("cuda")
        pp["body_pose"] = torch.Tensor(pp["body_pose"]).to(device=device)
        pp["betas"] = torch.Tensor(pp["betas"]).to(device=device)
        pp["cam"] = torch.Tensor(pp["cam"]).to(device=device)
        pp["global_orient"] = torch.Tensor(pp["global_orient"]).to(device=device)
        pp["full_pose"] = torch.Tensor(pp["full_pose"]).to(device=device)
        pp["full_pose"] = pp["full_pose"].view(len(pp["full_pose"]), -1, 9)
        # pp.pop("id")

        # pp.update({'full_pose': torch.cat([pp['global_orient'], pp['body_pose'], dim=1)})
        ##########################################
        # print("params_dict_ ----------", len(params_dict_["cam"]))

        # if len(params_dict['cam']) <= len(pp['cam']):
        # print("--- global orient ---")
        # print(pp["global_orient"])
        # pp['global_orient'] = pp['global_orient']
        # print('---- last ----')
        # print(pp['full_pose'][0][0][:])
        smpl_outs = self.smpl_model(**pp, return_verts=True, return_full_pose=True)

        outputs.update(
            {
                "params": pp,
                "verts": smpl_outs.vertices,
                "j3d": smpl_outs.joints,
                "joints_h36m17": smpl_outs.joints_h36m17,
                "joints_smpl24": smpl_outs.joints_smpl24,
                "poses": smpl_outs.full_pose,
            }
        )

        outputs.update(vertices_kp3d_projection(outputs))

        # else:
        #     smpl_outs = self.smpl_model(**params_dict, return_verts=True, return_full_pose=True)
        #
        #     outputs.update({'params': params_dict, 'verts': smpl_outs.vertices, 'j3d': smpl_outs.joints, \
        #                     'joints_h36m17': smpl_outs.joints_h36m17, 'joints_smpl24': smpl_outs.joints_smpl24,
        #                     'poses': smpl_outs.full_pose})
        #
        #     outputs.update(vertices_kp3d_projection(outputs))

        # print(self.window.global_orient_window)
        ###################

        # vertices = smpl_outs.vertices.detach().cpu().numpy().squeeze()[0]
        #
        # import pyrender
        # import trimesh
        # vertex_colors = np.ones([smpl_outs.vertices.detach().cpu().numpy().squeeze().shape[0], 4]) * [0.3, 0.3, 0.3, 0.8]
        # tri_mesh = trimesh.Trimesh(smpl_outs.vertices.detach().cpu().numpy().squeeze(), self.smpl_model.faces,
        #                            vertex_colors=vertex_colors)
        #
        # mesh = pyrender.Mesh.from_trimesh(tri_mesh)
        #
        # scene = pyrender.Scene()
        # scene.add(mesh)
        #
        # # if plot_joints:
        # #     sm = trimesh.creation.uv_sphere(radius=0.005)
        # #     sm.visual.vertex_colors = [0.9, 0.1, 0.1, 1.0]
        # #     tfs = np.tile(np.eye(4), (len(joints), 1, 1))
        # #     tfs[:, :3, 3] = joints
        # #     joints_pcl = pyrender.Mesh.from_trimesh(sm, poses=tfs)
        # #     scene.add(joints_pcl)
        #
        # pyrender.Viewer(scene, use_raymond_lighting=True)

        # import matplotlib.pyplot as plt
        # from mpl_toolkits.mplot3d import Axes3D
        # from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        # from scipy.spatial.transform import Rotation as R
        #
        # vertices = smpl_outs.vertices.detach().cpu().numpy().squeeze()
        # # for k in range(len(verts)):
        # # vertices = verts[k]
        # fig = plt.figure()
        # ax = fig.add_subplot(111, projection="3d")
        # mesh = Poly3DCollection(vertices[self.smpl_model.faces], alpha=0.3)
        # face_color = (1.0, 1.0, 0.9)
        # edge_color = (0.1, 0.2, 0.1)
        # mesh.set_edgecolor(edge_color)
        # mesh.set_facecolor(face_color)
        # ax.add_collection3d(mesh)
        # ax.set_xlim([-0.5, 0.5])
        # ax.set_ylim([-0.5, 0.5])
        # ax.set_zlim([-0.5, 0.5])
        # angles = pp["global_orient"].detach().cpu().numpy().squeeze()
        # # print(angles)
        # angles_d = R.from_rotvec(angles)
        # angles_d = angles_d.as_euler("xyz", degrees=True)
        # angles_deg = copy.deepcopy(angles_d)
        # # print(angles_d)
        # for i in range(3):
        #     if angles_deg[i] < 0:
        #         angles_deg[i] = angles_deg[i] + 360
        # x_angle = "rad %.2f deg %.2f, %.2f" % (angles[0], angles_d[0], angles_deg[0])
        # y_angle = "rad %.2f deg %.2f, %.2f" % (angles[1], angles_d[1], angles_deg[1])
        # z_angle = "rad %.2f deg %.2f, %.2f" % (angles[2], angles_d[2], angles_deg[2])
        # ax.set_xlabel("x %s" % x_angle)
        # ax.set_ylabel("y %s" % y_angle)
        # ax.set_zlabel("z %s" % z_angle)
        # ax.text(0.5, 0.6, 0.7, "frame " + str(self.window.count))
        # #
        # # # ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], color='r')
        # #
        # # # if plot_joints:
        # # #     ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], alpha=0.1)
        # plt.savefig("plots/axis_plots/plot_%03i.png" % self.window.count)
        # plt.show()

        # import open3d as o3d
        #
        # mesh = o3d.geometry.TriangleMesh()
        # mesh.vertices = o3d.utility.Vector3dVector(
        #     vertices)
        # mesh.triangles = o3d.utility.Vector3iVector(self.smpl_model.faces)
        # mesh.compute_vertex_normals()
        # mesh.paint_uniform_color([0.3, 0.3, 0.3])
        #
        # geometry = [mesh]
        # # if plot_joints:
        # #     joints_pcl = o3d.geometry.PointCloud()
        # #     joints_pcl.points = o3d.utility.Vector3dVector(joints)
        # #     joints_pcl.paint_uniform_color([0.7, 0.3, 0.3])
        # #     geometry.append(joints_pcl)
        #
        # o3d.visualization.draw_geometries(geometry)

        return outputs
