import copy
import numpy as np
import copy
import math
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
import torch


class window_filter:
    def __init__(self):
        self.window = []
        self.params_window = []
        self.global_orient_window = []
        self.count = 0

    def frame_add(self, params_dict, window_size, polynomial):
        self.window_size = window_size
        self.polynomial = polynomial
        if self.count < self.window_size:
            self.params_window.append(copy.deepcopy(params_dict))

        else:
            self.params_window.append(copy.deepcopy(params_dict))
            self.params_window = self.params_window[1:]

        self.count = self.count + 1

    def filtering(self, param_val, window_size, polynomial, param="N/A"):
        Combine_array_T = np.transpose(param_val)
        alldata_smoothed = list()

        if param == "global_orientation":
            #### cos sin smoothing ###
            rot_sin_sm = []
            rot_cos_sm = []
            for i in range(len(Combine_array_T)):
                A = copy.deepcopy(Combine_array_T[i])
                rot_sin = []
                rot_cos = []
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
                center_return[i] = math.atan2(rot_sin_sm_avg[i], rot_cos_sm_avg[i])
        else:
            for i in range(len(Combine_array_T)):
                A = copy.deepcopy(Combine_array_T[i])
                alldata_smoothed.append((savgol_filter(A, window_size, polynomial)))

            all_data = np.stack(alldata_smoothed)
            j = len(alldata_smoothed[0]) // 2
            center_return = all_data[:, j]
        return center_return

    def filter_savgol(self, param_dict, apply_filter=True):
        params_window = copy.deepcopy(self.params_window)
        pose = []
        shape = []
        cam = []
        ids = []
        if self.count >= self.window_size:
            for j in range(len(self.window)):
                smpl_pose_results = np.concatenate(
                    [params_window[j]["global_orient"], params_window[j]["body_pose"]],
                    1,
                )
                smpl_shape_results = params_window[j]["betas"]
                cam_results = params_window[j]["cam"]
                id = params_window[j]["id"]

                pose.append(smpl_pose_results)
                shape.append(smpl_shape_results)
                cam.append(cam_results)
                ids.append(id)

            cam2 = []
            pose2 = []
            betas2 = []
            id2 = []
            g_o2 = []

            for j in range(len(params_window[0]["id"])):  # ids
                id = params_window[0]["id"][j]
                cam1 = [params_window[0]["cam"][j]]
                pose1 = [params_window[0]["body_pose"][j]]
                betas1 = [params_window[0]["betas"][j]]
                g_o1 = [params_window[0]["global_orient"][j]]
                for k in range(1, self.window_size):
                    for h in range(len(params_window[k]["id"])):  # persons
                        if params_window[k]["id"][h] == id:
                            cam1.append(params_window[k]["cam"][h])  #
                            pose1.append(params_window[k]["body_pose"][h])
                            betas1.append(params_window[k]["betas"][h])
                            g_o1.append(params_window[k]["global_orient"][h])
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

            if apply_filter:
                for h in range(len(cam2)):
                    cam__.append(
                        self.filtering(cam2[h, :, :], self.window_size, self.polynomial)
                    )
                    pose__.append(
                        self.filtering(
                            pose2[h, :, :], self.window_size, self.polynomial
                        )
                    )
                    shape__.append(
                        self.filtering(
                            betas2[h, :, :], self.window_size, self.polynomial
                        )
                    )
                    g_o__.append(
                        self.filtering(
                            g_o2[h, :, :],
                            self.window_size,
                            self.polynomial,
                            "global_orientation",
                        )
                    )

            else:
                for h in range(len(cam2)):
                    cam__.append(cam2[h, -1, :])
                    pose__.append(pose2[h, -1, :])
                    shape__.append(betas2[h, -1, :])
                    g_o__.append(g_o2[h, -1, :])

            for g in range(len(params_window[-1]["id"])):
                if params_window[-1]["id"][g] not in id2:
                    id2.append(params_window[-1]["id"][g])
                    cam__.append(params_window[-1]["cam"][g])
                    shape__.append(params_window[-1]["betas"][g])
                    pose__.append(params_window[-1]["body_pose"][g])
                    g_o__.append(params_window[-1]["global_orient"][g])

            cam__ = np.stack(cam__)
            pose__ = np.stack(pose__)
            shape__ = np.stack(shape__)
            g_o__ = np.stack(g_o__)

            param_dict["body_pose"] = pose__
            param_dict["betas"] = shape__
            param_dict["cam"] = cam__
            param_dict["global_orient"] = g_o__
            # param_dict["deleted_ids"] = param_dict["deleted_ids"]
            return param_dict

        else:
            return param_dict


def global_orient_deg2rotvec(params_updated):
    global_orient = np.empty([len(params_updated["global_orient"]), 3])
    for i in range(len(params_updated["cam"])):
        global_orient[i][:] = Rotation.from_euler(
            "xyz", params_updated["global_orient"][i][:]
        ).as_rotvec()
    params_updated["global_orient"] = global_orient

    return params_updated


def convert_to_tensor(params_updated):
    device = torch.device("cuda")
    params_updated["body_pose"] = torch.Tensor(params_updated["body_pose"]).to(
        device=device
    )
    params_updated["betas"] = torch.Tensor(params_updated["betas"]).to(device=device)
    params_updated["cam"] = torch.Tensor(params_updated["cam"]).to(device=device)
    params_updated["global_orient"] = torch.Tensor(params_updated["global_orient"]).to(
        device=device
    )
    return params_updated
