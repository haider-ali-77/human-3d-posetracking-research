import os

# import sys
# import random

import numpy as np

# from human_3d import romp_smooth
from human_3d.expose import expose_smooth
from hardware.zed2 import CamConnector
import cv2
import pickle
from scipy.spatial import distance

from human_3d.ROMP.src.lib.utils.demo_utils import frames2video
from enum import Enum
from scipy.spatial.transform import Rotation
from envcore.utils import user_config


class run_mode(Enum):
    LIVE = 0
    SVO = 1
    SAVED_DATA = 2
    SVO_SAVED = 3


class RompConnector:
    """
    Class to connect 3D Human model (ROMP) with ZED 2 Camera hardware including stream and
    real XYZ coordinates of 3D persons
    """

    def __init__(
        self,
        zed_cam: CamConnector = None,
        config_path: str = None,
        smpl_neutral_path="human_3d/ROMP/models/smpl/SMPL_NEUTRAL.pkl",
        project_root=".",
        romp_visualizer=False,
        run_mode=run_mode.SVO,
        svo_path=None,
        saved_romp_data_path=None,
        saved_frames_path=None,
    ):
        """
        Initializes the Human 3D class and ZED 2 camera connector class
        Args:
            zed_cam: ZED camera connector object of already initialized
            config_path: ROMP config file path
            smpl_neutral_path:
            project_root:
            romp_visualizer: pyrenderer rendering on 2d frames using ROMP pipeline
            run_mode:
                mode for rendering and camera view (
                 runmode.LIVE ,
                 runmode.SVO ,
                 runmode.SAVED_DATA
                 )
            svo_path: Path for ZED svo file
            saved_romp_data_path: Path for ROMP data pkl file
            saved_frames_path: Path for frames data pkl file
        """

        # self.human3d = romp_smooth.human3d(
        #     config_path=config_path, romp_visualizer=romp_visualizer
        # )
        self.human3d = expose_smooth.Human3dExpose()

        self.run_mode = run_mode.value
        if zed_cam is None:
            if run_mode.value == 0:
                self.zed_cam = CamConnector()
            else:
                self.zed_cam = CamConnector(svo_filepath=svo_path)
            self.handle_zed_frame_update = True
        else:
            self.zed_cam = zed_cam
            self.handle_zed_frame_update = False

        self.graph_objects = []
        self.graph_objects_ids = []
        self.ids = []
        self.frame_count = 0
        self.frames_data_list = []
        self.frame = None
        # self.neutral_spine = self.get_romp_neutral_spine(
        #     os.path.join(project_root, smpl_neutral_path)
        # )
        self.frames_zed = []
        self.frames_3d = []
        self.frame_window = []
        self.saved_data = None
        self.depth_window = []
        self.saved_frames = None
        self.height_scale = {}

        if self.run_mode != 0:
            self.load_frame_romp_data(
                saved_romp_data_path, saved_frames_path, apply_filter=True
            )

        # with open("svo_data/del_frames/HD720_SN23261742_10-47-15.pkl", "rb") as file:
        #     self.del_frames = pickle.load(file)

        self.saved_frames_done = False
        self.saved_data_done = False

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self.out = cv2.VideoWriter(
            "svo_data/street_6_frames.avi", fourcc, 20.0, (1280, 720)
        )
        self.faces = None
        self.diff_keypoints_keys = {}
        self.frames_filter_list = []

    @staticmethod
    def coordinates_convert(img_shape, x, y, resized=1024):
        """
        Maps the coordinates of SMPL model frame on ZED2 frame
        Args:
            resized: resized image shape (square with padding)
            img_shape: ZED 2 frame shapeF
            x: SMPL coordinate x
            y: SMPL coordinate y

        Returns:
            x, y coordinates in ZED 2 frame

        """
        x_org = img_shape[1]  # 1280
        y_org = img_shape[0]  # 720
        resize_scale = (resized / 2) / x_org
        padding = (resized / 2 - (y_org * resize_scale)) / 2
        x_point = (x / 2) / resize_scale  # 1024/2 / 0.4
        y_point = ((y / 2) - padding) / resize_scale  # 1024/2 - 112 (/0.4)
        return int(x_point), int(y_point)

    def xyz_inf_nan_check(self, x, y, zed_xyz, frame_shape):
        """
        Checks for infinity or NaN values in the xyz coordinates
        Shifts pixels one by one around the main coordinates to
        find xyz meeting the requirements
        Args:
            x: Main coordinate x
            y: Main coordinate y
            zed_xyz: XYZ array obtained from ZED 2 point3D
            frame_shape: Shape of frame

        Returns:
            XYZ array without infinity or NaN values

        """
        # maty = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        # matx = np.transpose(maty)
        # jump = 1
        x_new = x
        y_new = y

        zed_xyz = np.array([0, 0, 0], dtype=np.float64)
        count = 0
        self.frame = cv2.rectangle(
            self.frame,
            (int(x - 15), int(y - 15)),
            (int(x + 10), int(y + 15)),
            (255, 0, 0),
            thickness=2,
        )

        for i in range(-15, 10):
            for j in range(-15, 15):
                x_new = x + i
                y_new = y + j
                if frame_shape[1] > x_new >= 0 and frame_shape[0] > y_new >= 0:
                    zed_value = self.zed_cam.get_XYZ(x_new, y_new)
                    if not (np.isnan(zed_value).any() or np.isinf(zed_value).any()):
                        zed_xyz += zed_value
                        count += 1
        if count == 0:
            print("count --> ", count)
        if not (np.isnan(zed_xyz).any() or np.isinf(zed_xyz).any()):
            zed_xyz = zed_xyz / count

        # while np.isnan(zed_xyz).any() or np.isinf(zed_xyz).any():
        #     for k in range(3):
        #         for j in range(3):
        #             x_new = x + jump * matx[k][j]
        #             y_new = y + jump * maty[k][j]
        #             if frame_shape[1] > x_new >= 0 and frame_shape[0] > y_new >= 0:
        #                 zed_xyz = self.zed_cam.get_XYZ(x_new, y_new)
        #     if jump > 100:
        #         break
        #     jump += 1

        return zed_xyz, x_new, y_new

    def draw_on_frame(self, x, y, text):
        """
        Draw mark on the center points of a person and
        writes the XYZ values obtained from ZED 2
        Args:
            x: Center point x
            y: Cneter point y
            zed_xyz: XYZ from ZED 2
            frame: Image frame

        Returns:
            Frame with marks and text values on it

        """
        self.frame = cv2.drawMarker(
            self.frame,
            (x, y),
            (0, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=10,
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        self.frame = cv2.putText(
            self.frame,
            str(text),
            (x + 5, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    def human_model_xyz(self, cam, pj2d, draw=False):
        """
        Computes the XYZ from the center points obtained from SMPL model
        Args:
            cam: "cam" parameter from SMPL model
            frame: input frame from ZED 2 feed
            draw: (True/False) Writes the xyz values on the frame

        Returns:
            XYZ obtained from ZED 2 for center point of each person
            (Nx3 where N is number of persons)
            Frame with values drawn over it

        """
        frame_shape = self.frame.shape
        zed_xyz = np.empty((len(cam), 3))
        center = np.empty((len(cam), 2))

        print("svo position before --->  ", self.frame_count)
        if self.frame_count > 11:
            self.zed_cam.zed.set_svo_position(self.frame_count - 11)
            self.zed_cam.zed.grab(self.zed_cam.runtime_parameters)

        for i in range(len(cam)):
            # center points from expose
            x = cam[i][1]
            y = cam[i][2]

            # uncomment one pair depending on choice of point for depth
            # x_ = int(((cam[i][1] + 1) / 2) * 1024)  # for cam points
            # y_ = int(((cam[i][2] + 1) / 2) * 1024)
            # x_ = int(((pj2d[i][6][0] + 1) / 2) * 1024)  # for spine2 points
            # y_ = int(((pj2d[i][6][1] + 1) / 2) * 1024)
            # x, y = self.coordinates_convert(frame_shape, x_, y_)

            if frame_shape[1] > x >= 0 and frame_shape[0] > y >= 0:
                # print(x, y)
                zed_xyz[i] = self.zed_cam.get_XYZ(x, y)
                zed_xyz[i], center[i][0], center[i][1] = self.xyz_inf_nan_check(
                    x, y, zed_xyz[i], frame_shape
                )
                if zed_xyz[i][2] < 0:
                    zed_xyz[i][2] = (
                        zed_xyz[i][2] * -1
                    )  # invert z axis to make it positive
                # invert x y
                # zed_xyz[i][:2] = zed_xyz[i][:2] * -1
                if draw:
                    self.draw_on_frame(x, y, zed_xyz[i][2])
            else:
                zed_xyz[i] = [np.nan, np.nan, np.nan]
                center[i] = np.array([0, 0])

        if self.frame_count > 11:
            self.zed_cam.zed.set_svo_position(self.frame_count + 11)
            self.zed_cam.zed.grab(self.zed_cam.runtime_parameters)
            self.zed_cam.zed.set_svo_position(self.frame_count + 11)

        print("svo position after --->  ", self.zed_cam.zed.get_svo_position())

        return zed_xyz, center

    def frame_human_xyz(self, cam, pj2d, draw=False):
        frame_xyz = np.empty((len(cam), 3))
        for i in range(len(cam)):
            # # uncomment one pair depending on choice of point for depth
            # # x_ = int(((cam[i][1] + 1) / 2) * 1024)  # for cam points
            # # y_ = int(((cam[i][2] + 1) / 2) * 1024)
            # x_ = int(((pj2d[i][6][0] + 1) / 2) * 1024)  # for spine2 points
            # y_ = int(((pj2d[i][6][1] + 1) / 2) * 1024)
            # x, y = self.coordinates_convert(frame_shape, x_, y_)
            # if frame_shape[1] > x >= 0 and frame_shape[0] > y >= 0:
            #     frame_xyz[i] = np.array([x_/1280 - 1, y_/720 - 1, 2])
            # else:
            #     frame_xyz[i] = [np.nan, np.nan, np.nan]
            #
            frame_xyz[i] = np.array([cam[i][1], cam[i][2], 2])
        return frame_xyz

    def plot_xyz_values(self, output):
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt

        zed_xyz = output["positions"]
        person_ids = output["id"]
        for person_id, position in zip(person_ids, zed_xyz):
            if person_id in self.graph_objects_ids:
                ind = self.graph_objects_ids.index(person_id)
                self.graph_objects[ind].append(position[0])
            else:
                self.graph_objects_ids.append(person_id)
                self.graph_objects.append([])
        if self.frame_count == 100:
            for i in range(len(self.graph_objects_ids)):
                plt.figure()
                plt.plot(self.graph_objects[i])
                plt.title("x - plot for id %i" % i)
                plt.xlabel("frames")
                plt.show()

    @staticmethod
    def ids_to_str(ids):
        str_ids = []
        for unique_id in ids:
            str_ids.append(str(unique_id))
        return str_ids

    @staticmethod
    def get_romp_neutral_spine(pkl_path):
        with open(pkl_path, "rb") as pfile:
            smpl_neutral = pickle.load(pfile, encoding="latin1")
        neutral_spine_joints = np.stack(
            [
                smpl_neutral["J"][3][:2],
                smpl_neutral["J"][6][:2],
                smpl_neutral["J"][9][:2],
            ]
        )
        return neutral_spine_joints

    def model_scale_factor(
        self,
        joints_2d,
        joints_3d,
        romp_factor,
        zed_xyz,
        draw=False,
    ):
        joint1_ind = 9
        joint2_ind = 3
        scale_factor = np.empty(len(joints_2d))
        for i in range(len(joints_2d)):
            dist_2d = distance.euclidean(
                joints_2d[i][joint1_ind], joints_2d[i][joint2_ind]
            )
            depth = zed_xyz[i][2]

            if draw:
                joint1_xy = [
                    int(((joints_2d[i][joint1_ind][0] + 1) / 2) * 1024),
                    int(((joints_2d[i][joint1_ind][1] + 1) / 2) * 1024),
                ]
                joint1_xy[0], joint1_xy[1] = self.coordinates_convert(
                    self.frame.shape, *joint1_xy
                )
                if (
                    self.frame.shape[1] > joint1_xy[0] >= 0
                    and self.frame.shape[0] > joint1_xy[1] >= 0
                ):
                    self.draw_on_frame(*joint1_xy, dist_2d)
                    self.draw_on_frame(joint1_xy[0], joint1_xy[1] + 50, depth)

            # vec_dist = distance.euclidean(joints_3d[i][3][:], joints_3d[i][9][:])
            # joint1_xy = [
            #     int(((joints_2d[i][joint1_ind][0] + 1) / 2) * 1024),
            #     int(((joints_2d[i][joint1_ind][1] + 1) / 2) * 1024),
            # ]
            # joint2_xy = [
            #     int(((joints_2d[i][joint2_ind][0] + 1) / 2) * 1024),
            #     int(((joints_2d[i][joint2_ind][1] + 1) / 2) * 1024),
            # ]
            # joint1_xy[0], joint1_xy[1] = self.coordinates_convert(
            #     self.frame.shape, *joint1_xy
            # )
            # joint2_xy[0], joint2_xy[1] = self.coordinates_convert(
            #     self.frame.shape, *joint2_xy
            # )
            # if (
            #     self.frame.shape[0] > joint1_xy[0] >= 0
            #     and self.frame.shape[1] > joint1_xy[1] >= 0
            #     and self.frame.shape[0] > joint2_xy[0] >= 0
            #     and self.frame.shape[1] > joint2_xy[1] >= 0
            # ):
            #     joint1 = np.asarray(self.zed_cam.get_XYZ(*joint1_xy))
            #     joint1,_,_ = self.xyz_inf_nan_check(*joint1_xy, joint1, self.frame.shape)
            #     joint2 = np.asarray(self.zed_cam.get_XYZ(*joint2_xy))
            #     joint2,_,_ = self.xyz_inf_nan_check(*joint2_xy, joint2, self.frame.shape)
            # else:
            #     joint1 = [np.nan, np.nan, np.nan]
            #     joint2 = [np.nan, np.nan, np.nan]
            #
            # if not (np.isnan(joint1).any() or np.isinf(joint1).any()) and not (
            #     np.isnan(joint2).any() or np.isinf(joint2).any()
            # ):
            #     real_dist = distance.euclidean(joint1[:2], joint2[:2])
            #     scale_factor[i] = real_dist / vec_dist
            #     if draw:
            #         self.draw_on_frame(*joint1_xy, dist_2d[i])
            #         # self.draw_on_frame(*joint2_xy, "z = %0.3f" % joint2[2])
            #         self.draw_on_frame(*joint2_xy, "")
            # else:
            #     scale_factor[i] = 1

        return scale_factor

    def adjust_saved_vertices(self, vertices, joints_3d, scale_factor, zed_xyz):
        if scale_factor is not None:
            for i in range(len(scale_factor)):
                vertices[i][:][:] = vertices[i][:][:] * scale_factor[i]
                # joints_3d[i][:][:] = joints_3d[i][:][:] * scale_factor[i]
                if zed_xyz[i][2] >= 1:
                    vertices[i][:][:] = vertices[i][:][:] * zed_xyz[i][2] * 1.33
                    # joints_3d[i][:][:] = joints_3d[i][:][:] * zed_xyz[i][2] * 1.33
                else:
                    # vertices[i][:][:] = vertices[i][:][:] / zed_xyz[i][2] * 1.5
                    pass
        return vertices, joints_3d

    def vertices_height(self, vertices, center, draw=False):
        height = np.empty(len(vertices))
        for i in range(len(vertices)):
            low = np.min(vertices[i, :, 1])
            high = np.max(vertices[i, :, 1])
            height[i] = abs(high - low)
            if not np.isnan(center).any() and draw:
                self.draw_on_frame(int(center[i][0]), int(center[i][1]), height[i])
        return height

    def frame_delay_adjust(self, delay):
        if self.frame_count > delay:
            self.frame_window.append(self.frame)
            self.frame = self.frame_window[0]
            self.frame_window = self.frame_window[1:]
        else:
            self.frame_window.append(self.frame)

    def load_frame_romp_data(self, data_path, frames_path, apply_filter=True):
        if self.run_mode == 1:
            pass
        elif self.run_mode == 2:
            self.saved_data = load_data(data_path)
            if apply_filter:
                self.saved_data = zed_xyz_filter(self.saved_data)
            self.saved_frames = load_data(frames_path)
        elif self.run_mode == 3:
            self.saved_data = load_data(data_path)

    def models_scaling(self, vertices, scale):
        for i in range(len(vertices)):
            vertices[i][:][:] = vertices[i][:][:] * scale
        return vertices

    def run_from_file(self, apply_filter=True, save_video=True):
        delay = 11
        t_frames = len(self.saved_data)
        if self.frame_count + delay < t_frames and self.saved_data is not None:
            output = self.saved_data[self.frame_count]
            if self.saved_frames is not None:
                frame_shape = self.saved_frames[0].shape
            else:
                frame_shape = None
            mid_point = self.get_keypoints(
                output["vertices"],
                output["romp_cam"],
                output["id"],
                frame_shape=frame_shape,
                diff_keypoint=True,
                draw=True,
            )
            output.update({"diff_keypoints": self.diff_keypoints_keys})
            # if apply_filter:
            #     output["vertices"], output["joints_3d"] = self.adjust_saved_vertices(
            #         output["vertices"],
            #         output["joints_3d"],
            #         output["scale_factor"],
            #         output["positions"],
            #     )

            # self.compute_height_scale(
            #     output["id"], output["romp_cam"][:, 0], output["positions"]
            # )
            # output["vertices"] = self.adjust_vertices_height(
            #     output["id"], output["vertices"]
            # )
            output["vertices"] = self.models_scaling(output["vertices"], 1.3)

            frame_delay = delay
            show_frame = True
            if show_frame:
                if self.frame_count - frame_delay >= 0:
                    width = int(1280 * 0.7)
                    height = int(720 * 0.7)
                    img = self.saved_frames[self.frame_count - frame_delay]
                    for i in range(len(output["vertices"])):
                        try:
                            img = cv2.drawMarker(
                                img,
                                (int(mid_point[i][0]), int(mid_point[i][1])),
                                (0, 0, 255),
                                markerType=cv2.MARKER_CROSS,
                                markerSize=10,
                                thickness=2,
                                line_type=cv2.LINE_AA,
                            )
                        except Exception as e:
                            print(e)
                    # text = (
                    #     str(self.zed_cam.zed.get_current_fps())
                    #     + "    "
                    #     + str(self.zed_cam.zed.get_camera_information().camera_fps)
                    # )
                    # img = cv2.putText(
                    #     img,
                    #     text,
                    #     (100, 20),
                    #     cv2.FONT_HERSHEY_SIMPLEX,
                    #     0.4,
                    #     (0, 0, 255),
                    #     1,
                    #     cv2.LINE_AA,
                    # )
                    if save_video:
                        self.out.write(img[:, :, :3])
                    cv2.imshow(
                        "ZED frame",
                        cv2.resize(img, [width, height]),
                    )
                    cv2.waitKey(1)
            ret = True
        else:
            output = None
            ret = False
        self.frame_count += 1
        return ret, output

    def run(
        self,
        frame_skip=0,
        save_frames=False,
        save_romp_data=False,
        romp_renderer=False,
        save_frame_path="",
        save_romp_path="",
    ):
        if self.run_mode == 0 or self.run_mode == 1:
            ret, output = self.run_live(
                frame_skip,
                save_frames,
                save_romp_data,
                romp_renderer,
                save_frame_path,
                save_romp_path,
            )
            return ret, output
        elif self.run_mode == 3:
            ret, output = self.run_svo_saved(frame_skip, delay=11)
            return ret, output
        elif self.run_mode == 2:
            ret, output = self.run_from_file()
            return ret, output
        else:
            print("Set appropriate run mode")

    def run_svo_saved(self, frame_skip, delay, ret=True, save_video=True):
        delay = 11
        t_frames = len(self.saved_data)
        if self.frame_count + delay < t_frames and self.saved_data is not None:
            output = self.saved_data[self.frame_count]
            self.zed_cam.zed.set_svo_position(delay + self.frame_count)

            if self.saved_frames is not None:
                frame_shape = self.saved_frames[0].shape
            else:
                frame_shape = None
            self.get_keypoints(
                output["vertices"],
                output["romp_cam"],
                output["id"],
                frame_shape=frame_shape,
                diff_keypoint=True,
                draw=True,
            )
            output.update({"diff_keypoints": self.diff_keypoints_keys})

            output["vertices"] = self.models_scaling(output["vertices"], 1.3)

            # frame_delay = delay
            show_frame = True
            if show_frame:
                width = int(1280 * 0.7)
                height = int(720 * 0.7)
                # img = self.saved_frames[self.frame_count - frame_delay]
                img = self.zed_cam.fetch_left_frame()
                if save_video:
                    self.out.write(img[:, :, :3])
                cv2.imshow(
                    "ZED frame",
                    cv2.resize(img, [width, height]),
                )
                cv2.waitKey(1)
            ret = True
        else:
            output = None
            ret = False
        self.frame_count += 1
        return ret, output

    def run_live(
        self,
        frame_skip=0,
        save_frames=False,
        save_romp_data=False,
        romp_renderer=False,
        save_frame_path="",
        save_romp_path="",
        ret=True,
    ):
        """
        Runs 3D human model (ROMP) on each frame update obtained from ZED 2 left camera
        Returns:
            ret: Frame update flag
            romp_dict: Dictionary of parameters obtained from 3D human model
            zed_xyz: Real XYZ for each person (Nx3 where N is number of persons in frame)

        """

        # if self.zed_cam.zed.get_svo_position() in self.del_frames:
        #     self.zed_cam.zed.set_svo_position(self.zed_cam.zed.get_svo_position() + 1)

        if self.run_mode == 1:
            print("SVO frame  --->  ", self.zed_cam.zed.get_svo_position())
        if self.handle_zed_frame_update:
            ret = self.zed_cam.request_frame_update()
        if self.zed_cam.frame_number % (frame_skip + 1) != 0 and frame_skip != 0:
            # self.zed_cam.zed.set_svo_position(self.zed_cam.zed.get_svo_position() + frame_skip)
            return ret, None

        if ret:
            self.frame = self.zed_cam.fetch_left_frame()
            self.frame_count += 1
            window_size = user_config.config["model estimator"].getint(
                "filter_window_size"
            )

            left_frame_rgb = cv2.cvtColor(self.frame[:, :, :3], cv2.COLOR_RGB2BGR)
            romp_dict = self.human3d.process_frame(left_frame_rgb)

            # ##### delay #####
            if self.frame_count <= (window_size + 1) / 2:
                self.frames_filter_list.append(self.frame)
            else:
                self.frames_filter_list.append(self.frame)
                self.frames_filter_list = self.frames_filter_list[1:]
            self.frame = self.frames_filter_list[0]
            # ##### delay #####
            # self.frame_delay_adjust(3)

            self.faces = romp_dict["faces"]

            romp_dict["global_orientation"] = romp_dict["global_orient"].copy()

            if romp_dict["global_orient"].ndim > 2:
                angles = []
                for global_orient in romp_dict["global_orient"]:
                    angle = Rotation.from_matrix(global_orient)
                    angle_euler = angle.as_euler("xyz", degrees=True)
                    angles.append(angle_euler)
                np.stack(angles)
                romp_dict.pop("global_orient")
                romp_dict["global_orient"] = angles

            if romp_dict["global_orientation"].ndim > 2:
                angles = []
                for global_orient in romp_dict["global_orientation"]:
                    angle = Rotation.from_matrix(global_orient)
                    angle_euler = angle.as_euler("xyz", degrees=True)
                    angles.append(angle_euler)
                np.stack(angles)
                romp_dict.pop("global_orientation")
                romp_dict["global_orientation"] = angles

            romp_dict["global_orient"] = romp_dict["global_orientation"]

            if romp_renderer:
                self.human3d.romp_rendering()
                # self.human3d.display_output(romp_render=False, romp_img=False)
                zed_xyz, center = self.human_model_xyz(
                    romp_dict["cam"],
                    romp_dict["pj2d"],
                    draw=False,
                )
                self.xyz_3d_frame(romp_dict, zed_xyz, draw=True)
            else:
                zed_xyz, center = self.human_model_xyz(
                    romp_dict["cam"], romp_dict["pj2d"]
                )

                frame_xyz = self.frame_human_xyz(romp_dict["cam"], romp_dict["pj2d"])
                # zed_xyz = frame_xyz

            romp_dict["id"] = self.ids_to_str(romp_dict["id"])

            if romp_dict["cam"].ndim > 1:
                scale_factor = romp_dict["cam"][:, 0]
            else:
                scale_factor = 1
            # scale_factor = self.model_scale_factor(
            #     romp_dict["pj2d"],
            #     romp_dict["joints_3d"],
            #     romp_dict["cam"][:,0],
            #     zed_xyz,
            #     draw=True
            # )
            # romp_dict["verts"] = self.adjust_vertices(
            #     romp_dict["verts"], scale_factor, zed_xyz
            # )

            # self.vertices_height(romp_dict["verts"], center)
            if romp_dict["cam"].ndim > 1:
                self.get_keypoints(
                    romp_dict["verts"],
                    romp_dict["cam"],
                    romp_dict["id"],
                    frame_shape=self.frame.shape,
                    draw=True,
                    diff_keypoint=True,
                )

            # self.compute_height_scale(romp_dict["id"], romp_dict["cam"][:, 0], zed_xyz)
            # romp_dict["verts"] = self.adjust_vertices_height(
            #     romp_dict["id"], romp_dict["verts"]
            # )

            # self.display_fps(frame_skip)
            self.display_outputs_frames(romp_3d_ZED_xyz=False, ZED_frames=True)
            if save_frames:
                self.frames_zed.append(self.frame)
                # self.frames_zed.append(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
                if romp_renderer:
                    self.frames_3d.append(self.human3d.frame_3d[:, :, ::-1])

            human3d_output = {
                "id": self.ids_to_str(romp_dict["id"]),
                "vertices": romp_dict["verts"],
                "positions": zed_xyz,
                "positions_frame": frame_xyz,
                "deleted_ids": self.ids_to_str(romp_dict["deleted_ids"]),
                "joints_3d": romp_dict["joints_3d"],
                "global_orient": romp_dict["global_orient"],
                "romp_cam": romp_dict["cam"],
                "joints_2d": romp_dict["pj2d"],
                "global_orientation": romp_dict["global_orientation"],
                "disappeared": romp_dict["disappeared"],
                "hd_params": romp_dict["hd_params"],
            }
            print("=================== shapes ===================")
            print("       id                 -->  ", len(human3d_output["id"]))
            print("       vertices           -->  ", human3d_output["vertices"].shape)
            print("       positions          -->  ", human3d_output["positions"].shape)
            print(
                "       positions_frame    -->  ",
                human3d_output["positions_frame"].shape,
            )
            print("       deleted_ids        -->  ", len(human3d_output["deleted_ids"]))
            print("       joints_3d          -->  ", human3d_output["joints_3d"].shape)
            print(
                "       global_orient      -->  ", len(human3d_output["global_orient"])
            )
            print("       romp_cam           -->  ", human3d_output["romp_cam"].shape)
            print("       joints_2d          -->  ", human3d_output["joints_2d"].shape)
            print(
                "       global_orientation -->  ", len(human3d_output["global_orient"])
            )
            print("       disappeared        -->  ", human3d_output["disappeared"])
            print("=================== shapes ===================")

        else:
            # No human model from ROMP
            scale_factor = None
            human3d_output = {
                "id": [],
                "vertices": np.array([]),
                "positions": np.array([]),
                "positions_frame": np.array([]),
                "deleted_ids": [],
                "joints_3d": [],
                "global_orient": [],
                "romp_cam": [],
                "joints_2d": [],
                "global_orientation": [],
                "disappeared": [],
                "hd_params": None,
            }
        if (
            not ret
            or (self.zed_cam.frame_number % 100) == 0  # self.frame_count
            and not self.saved_frames_done
        ):
            if save_frames:
                print("saving frames data")
                with open(save_frame_path, "wb") as file:
                    pickle.dump(self.frames_zed, file)
                if self.zed_cam.frame_number < self.frame_count:
                    self.saved_frames_done = True
        if save_romp_data:
            self.save_frames_data(ret, human3d_output, scale_factor, save_romp_path)
        human3d_output.update({"diff_keypoints": self.diff_keypoints_keys})
        return ret, human3d_output

    def compute_height_scale(self, ids, romp_scale, zed_xyz):
        for i in range(len(ids)):
            if ids[i] not in self.height_scale.keys() or self.frame_count < 100:
                scale = romp_scale[i] * zed_xyz[i][2] * 1.33
                self.height_scale.update({ids[i]: scale})

    def get_height_scale(self, id):
        return self.height_scale[id]

    def adjust_vertices_height(self, ids, vertices):
        for i in range(len(ids)):
            vertices[i][:][:] = vertices[i][:][:] * self.get_height_scale(ids[i])
        return vertices

    def display_fps(self, frame_skip):
        text = (
            "fps: [ frame-skip: "
            + str(round(self.zed_cam.zed.get_current_fps()))
            + "    zed: "
            + str(round(self.zed_cam.zed.get_camera_information().camera_fps))
            + "    romp: "
            + str(round(self.zed_cam.zed.get_current_fps() / (frame_skip + 1)))
            + " ]"
        )
        self.frame = cv2.putText(
            self.frame,
            text,
            (100, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    def save_frames_data(self, ret, output, scale_factor, save_path):
        output.update({"scale_factor": scale_factor})
        self.frames_data_list.append(output)
        # if self.frame_count == stop_frame:
        if (
            not ret
            or self.zed_cam.frame_number % 100 == 0  # < self.frame_count
            and not self.saved_data_done
        ):
            print("saving data")
            with open(
                save_path,
                "wb",
            ) as file:
                pickle.dump(self.frames_data_list, file)
            if self.zed_cam.frame_number < self.frame_count:
                self.saved_data_done = True
            # self.frames_data_list = []
        print("frame count  --->  ", self.frame_count)

    def assign_diff_keypoints(self, keypoint_dict, vertices, ids):
        keys = list(keypoint_dict.keys())
        ind = 0
        diff_keypoints = np.empty((len(vertices), 2))
        for i in range(len(vertices)):
            if ind > len(keys) - 1:
                ind = 0
            diff_keypoints[i] = keypoint_dict[keys[ind]]["points"][i]
            self.diff_keypoints_keys.update(
                {ids[i]: [keys[ind], keypoint_dict[keys[ind]]["vertex"]]}
            )

            ind += 1
        return diff_keypoints

    def get_keypoints(
        self, vertices, cam, ids, frame_shape, diff_keypoint=True, draw=True
    ):
        self.keypoint_dict = {
            "l_shoulder": {
                # "vertex": 3009,
                "vertex": 4482,
            },
            "center_chest": {
                # "vertex": 3079,
                "vertex": 5937,
            },
            "r_shoulder": {
                # "vertex": 6468,
                "vertex": 7218,
            },
            "l_elbow": {
                # "vertex": 1656,
                "vertex": 5279,
            },
            "r_elbow": {
                # "vertex": 5122,
                "vertex": 8716,
            },
        }

        for key in self.keypoint_dict:
            self.keypoint_dict[key].update({"points": np.empty((len(vertices), 2))})
        #     for i in range(len(vertices)):
        #         vertex_point = vertices[i][self.keypoint_dict[key]["vertex"]][:]
        #         point_3d_proj = vertex_point[:2] * cam[i][0]
        #         point_3d_proj += cam[i][1:]
        #
        #         point_3d_proj_fixed = [
        #             ((point_3d_proj[0] + 1) / 2) * 1024,
        #             ((point_3d_proj[1] + 1) / 2) * 1024,
        #         ]
        #         if self.frame is not None:
        #             frame_shape = self.frame.shape
        #         else:
        #             frame_shape = (720, 1280, 4)
        #         x, y = self.coordinates_convert(
        #             frame_shape, point_3d_proj_fixed[0], point_3d_proj_fixed[1]
        #         )
        #         if frame_shape[1] > x >= 0 and frame_shape[0] > y >= 0:
        #             # keypoint_dict.__getitem__(key).__getitem__('points')[i][0] = x
        #             self.keypoint_dict[key]["points"][i][0] = x
        #             self.keypoint_dict[key]["points"][i][1] = y
        #             if draw:
        #                 self.draw_on_frame(x, y, "")

        if diff_keypoint:
            return self.assign_diff_keypoints(self.keypoint_dict, vertices, ids)
        else:
            return self.keypoint_dict["center_chest"]["points"]

    def xyz_3d_frame(self, romp_dict, zed_xyz, draw=True):
        for i in range(len(romp_dict["pj2d"])):
            point1 = [
                int(((romp_dict["pj2d"][i][52][0] + 1) / 2) * 1024),
                int(((romp_dict["pj2d"][i][52][1] + 1) / 2) * 1024),
            ]
            # point2 = [
            #     int(((romp_dict["pj2d"][i][17][0] + 1) / 2) * 1024),
            #     int(((romp_dict["pj2d"][i][17][1] + 1) / 2) * 1024),
            # ]
            # center = [(point1[0] + point2[0]) // 2, (point1[1] + point2[1]) // 2]
            x = point1[0]
            y = point1[1]
            if draw:
                self.human3d.frame_3d = cv2.drawMarker(
                    self.human3d.frame_3d,
                    (x, y),
                    (0, 0, 255),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=5,
                    thickness=2,
                    line_type=cv2.LINE_AA,
                )
                xyz = ["x", "y", "z"]
                for j in range(3):
                    self.human3d.frame_3d = cv2.putText(
                        self.human3d.frame_3d,
                        "%s: %0.3f" % (xyz[j], zed_xyz[i][j]),
                        (x - 25, y - 50 - (10 * j)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (255, 0, 0),
                        1,
                        cv2.LINE_AA,
                    )

    def get_expose_faces(self):
        with open("human_3d/expose/data/models/smplx/SMPLX_NEUTRAL.pkl", "rb") as file:
            smpl = pickle.load(file, encoding="latin1")
        self.faces = smpl["f"]
        return self.faces

    def display_outputs_frames(
        self,
        romp_3d_ZED_xyz=False,
        ZED_frames=True,
    ):
        if romp_3d_ZED_xyz:
            cv2.imshow("ROMP 3D Render", self.human3d.frame_3d)
            cv2.waitKey(1)
        if ZED_frames:
            cv2.imshow("ZED Frames", self.frame)
            cv2.waitKey(1)

    def save_video_frames(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        if not os.path.isdir(output_dir):
            output_dir = "."
        print("Writing results ...")

        frames2video(self.frames_zed, os.path.join(output_dir + "zed.mp4"), fps=30)
        frames2video(self.frames_3d, os.path.join(output_dir + "3d_romp.mp4"), fps=30)

    def raw_svo_frames(self):
        ret = self.zed_cam.request_frame_update()
        self.frame = self.zed_cam.fetch_left_frame()
        self.frame_count += 1

        self.draw_on_frame(20, 20, self.frame_count)
        cv2.imshow("svo_raw", self.frame)
        cv2.waitKey(10)
        return ret


def load_data(file_path):
    try:
        with open(file_path, "rb") as file:
            data = pickle.load(file)
        return data
    except Exception as e:
        print(e)


def _nan_helper(y):
    return np.isnan(y), lambda z: z.nonzero()[0]


def _inf_helper(y):
    return np.isinf(y), lambda z: z.nonzero()[0]


def zed_xyz_filter(romp_data):
    from scipy.signal import savgol_filter

    objects_ids = []
    positions = []
    frame_ind = 0
    id_add_ind = []
    output_new = []

    for output in romp_data:
        person_ids = output["id"]
        zed_xyz = output["positions"]
        for person_id, position in zip(person_ids, zed_xyz):
            if person_id in objects_ids:
                ind = objects_ids.index(person_id)
                positions[ind].append(position)
            else:
                id_add_ind.append(frame_ind)
                objects_ids.append(person_id)
                positions.append([])
                positions[-1].append(position)
        frame_ind += 1

    positions_new = []
    for i in range(len(positions)):
        positions_ = np.stack(positions[i])
        if positions_[:, 0].shape[0] > 121:
            # place filter here #
            filtered_xyz = []
            for k in range(3):
                if k == 2:
                    filtered = savgol_filter(positions_[:, k], 121, 1)
                    # filtered = savgol_filter(filtered,  121, 1)
                elif k == 1:
                    filtered = savgol_filter(positions_[:, k], 61, 1)
                else:
                    filtered = savgol_filter(positions_[:, k], 31, 1)
                nans, x = _nan_helper(filtered)
                try:
                    filtered[nans] = np.interp(x(nans), x(~nans), filtered[~nans])
                    infs, x = _inf_helper(filtered)
                    filtered[infs] = np.interp(x(infs), x(~infs), filtered[~infs])
                    filtered_xyz.append(filtered)
                except Exception as e:
                    print(e)
                    filtered_xyz.append(filtered)
            # place filter here #
            filtered_xyz = np.transpose(np.stack(filtered_xyz))
            positions_new.append(filtered_xyz)
        else:
            positions_new.append(positions_)

    id_counter = np.zeros(len(objects_ids), dtype=int)
    for i in range(len(romp_data)):
        pos_frame = []
        for prev_id in romp_data[i]["id"]:
            indd = objects_ids.index(prev_id)
            pos_frame.append(positions_new[indd][id_counter[indd]])
            id_counter[indd] += 1

        if len(pos_frame) > 0:
            pos_frame_ = np.stack(pos_frame)
            frame_out = {
                "positions": pos_frame_,
                "id": romp_data[i]["id"],
                "vertices": romp_data[i]["vertices"],
                "deleted_ids": romp_data[i]["deleted_ids"],
                "scale_factor": romp_data[i]["scale_factor"],
                "global_orient": romp_data[i]["global_orient"],
                "joints_3d": romp_data[i]["joints_3d"],
                "romp_cam": romp_data[i]["romp_cam"],
                "joints_2d": romp_data[i]["joints_2d"],
                "positions_frame": romp_data[i]["positions_frame"],
                "global_orientation": romp_data[i]["global_orientation"],
                "disappeared": romp_data[i]["disappeared"],
            }
        else:
            frame_out = {
                "positions": np.array([]),
                "id": romp_data[i]["id"],
                "vertices": romp_data[i]["vertices"],
                "deleted_ids": romp_data[i]["deleted_ids"],
                "scale_factor": romp_data[i]["scale_factor"],
                "global_orient": romp_data[i]["global_orient"],
                "joints_3d": romp_data[i]["joints_3d"],
                "romp_cam": romp_data[i]["romp_cam"],
                "joints_2d": romp_data[i]["joints_2d"],
                "positions_frame": romp_data[i]["positions_frame"],
                "global_orientation": romp_data[i]["global_orientation"],
                "disappeared": romp_data[i]["disappeared"],
            }
        output_new.append(frame_out)
    return output_new


if __name__ == "__main__":
    # root_dir = os.path.dirname(__file__)
    #
    # if root_dir not in sys.path:
    #     sys.path.insert(0, root_dir)
    #
    con = RompConnector(
        config_path="human_3d/ROMP/src/configs/video.yml", romp_visualizer=False
    )
    ret = True
    while ret:
        ret, human3d_output = con.run(1, save_frames=False, romp_renderer=False)
        # con.plot_xyz_values(human3d_output)
        print(con.frame_count)
    # con.save_video_frames("svo_data/")
    # con.save_frames_video()

    # file_path = (
    #     "svo_data/romp_data_HD720_SN23261742_16-52-55_with_scale.pkl"
    # )
    # zed_xyz_filter(file_path)

    # while ret:
    #     ret = con.raw_svo_frames()
