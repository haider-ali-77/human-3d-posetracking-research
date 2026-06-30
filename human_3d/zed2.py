import os
import sys
import numpy as np
from human_3d import romp_smooth
from hardware.zed2 import CamConnector
import cv2
import pickle

# from scipy.spatial import distance

from human_3d.ROMP.src.lib.utils.demo_utils import frames2video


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
    ):
        """
        Initializes the Human 3D class and ZED 2 camera connector class
        Args:
            zed_cam: ZED camera connector object of already initialized
            config_path: ROMP config file path
        """
        self.human3d = romp_smooth.human3d(
            config_path=config_path, romp_visualizer=romp_visualizer
        )

        if zed_cam is None:
            self.zed_cam = CamConnector(
                svo_filepath="/home/ahmed/Documents/ZED/HD720_SN23261742_15-54-24.svo"
            )
        else:
            self.zed_cam = zed_cam

        self.graph_objects = []
        self.graph_objects_ids = []
        self.ids = []
        self.frame_count = 0
        self.frames_data_list = []
        self.frame = None
        self.neutral_spine = self.get_romp_neutral_spine(
            os.path.join(project_root, smpl_neutral_path)
        )
        self.frames_zed = []
        self.frames_3d = []
        self.frame_window = []

    @staticmethod
    def coordinates_convert(img_shape, x, y, resized=1024):
        """
        Maps the coordinates of SMPL model frame on ZED2 frame
        Args:
            resized: resized image shape (square with padding)
            img_shape: ZED 2 frame shape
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
        # x_point = x / 1024 * x_org
        # # y_point = ((y/(1024/x_org*y_org)) * y_org) - 112
        # y_point = y - 112  # ((1024 - y_org) / 2)  # 152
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
        maty = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        matx = np.transpose(maty)
        jump = 1
        x_new = x
        y_new = y
        while np.isnan(zed_xyz).any() or np.isinf(zed_xyz).any():
            for k in range(3):
                for j in range(3):
                    x_new = x + jump * matx[k][j]
                    y_new = y + jump * maty[k][j]
                    if frame_shape[1] > x_new >= 0 and frame_shape[0] > y_new >= 0:
                        zed_xyz = self.zed_cam.get_XYZ(x_new, y_new)
            if jump > 100:
                break
            jump += 1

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
        for i in range(len(cam)):
            # uncomment one pair depending on choice of point for depth
            # x_ = int(((cam[i][1] + 1) / 2) * 1024)  # for cam points
            # y_ = int(((cam[i][2] + 1) / 2) * 1024)
            x_ = int(((pj2d[i][6][0] + 1) / 2) * 1024)  # for spine2 points
            y_ = int(((pj2d[i][6][1] + 1) / 2) * 1024)
            x, y = self.coordinates_convert(frame_shape, x_, y_)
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
                if draw:
                    self.draw_on_frame(x, y, zed_xyz[i][2])
            else:
                zed_xyz[i] = [np.nan, np.nan, np.nan]
                center[i] = np.array([0, 0])

        return zed_xyz, center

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
        draw=False,
    ):
        # joint1_ind = 9
        # joint2_ind = 3
        # scale_factor = np.empty(len(joints_2d))
        # for i in range(len(joints_2d)):
        #     vec_dist = distance.euclidean(joints_3d[i][3][:], joints_3d[i][9][:])
        #     joint1_xy = [
        #         int(((joints_2d[i][joint1_ind][0] + 1) / 2) * 1024),
        #         int(((joints_2d[i][joint1_ind][1] + 1) / 2) * 1024),
        #     ]
        #     joint2_xy = [
        #         int(((joints_2d[i][joint2_ind][0] + 1) / 2) * 1024),
        #         int(((joints_2d[i][joint2_ind][1] + 1) / 2) * 1024),
        #     ]
        #     joint1_xy[0], joint1_xy[1] = self.coordinates_convert(
        #         self.frame.shape, *joint1_xy
        #     )
        #     joint2_xy[0], joint2_xy[1] = self.coordinates_convert(
        #         self.frame.shape, *joint2_xy
        #     )
        #     if self.frame.shape[0] > joint1_xy[0] >= 0 and \
        #             self.frame.shape[1] > joint1_xy[1] >= 0 and \
        #             self.frame.shape[0] > joint2_xy[0] >= 0 and \
        #             self.frame.shape[1] > joint2_xy[1] >= 0:
        #         joint1 = self.zed_cam.get_XYZ(*joint1_xy)
        #         joint1 = self.xyz_inf_nan_check(*joint1_xy, joint1, self.frame.shape)
        #         joint2 = self.zed_cam.get_XYZ(*joint2_xy)
        #         joint2 = self.xyz_inf_nan_check(*joint2_xy, joint2, self.frame.shape)
        #     else:
        #         joint1 = [np.nan, np.nan, np.nan]
        #         joint2 = [np.nan, np.nan, np.nan]
        #
        #     if not (np.isnan(joint1).any() or np.isinf(joint1).any()) and not (
        #         np.isnan(joint2).any() or np.isinf(joint2).any()
        #     ):
        #         real_dist = distance.euclidean(joint1[:2], joint2[:2])
        #         scale_factor[i] = real_dist / vec_dist
        #         if draw:
        #             self.draw_on_frame(*joint1_xy, romp_factor[i])
        #             self.draw_on_frame(*joint2_xy, "z = %0.3f" % joint2[2])
        #             self.draw_on_frame(*joint2_xy, "")
        #     else:
        #         scale_factor[i] = 1

        return romp_factor

    def adjust_vertices(self, vertices, scale_factor, zed_xyz):
        for i in range(len(scale_factor)):
            pass
            # if scale_factor[i] <= 1:
            vertices[i][:][:] = vertices[i][:][:] * scale_factor[i]
            if zed_xyz[i][2] >= 1:
                vertices[i][:][:] = vertices[i][:][:] * zed_xyz[i][2] * 1.33
            else:
                # vertices[i][:][:] = vertices[i][:][:] / zed_xyz[i][2] * 1.5
                pass
        return vertices

    def vertices_height(self, vertices, center, draw=False):
        height = np.empty(len(vertices))
        for i in range(len(vertices)):
            low = np.min(vertices[i, :, 1])
            high = np.max(vertices[i, :, 1])
            height[i] = abs(high - low)
            if not np.isnan(center).any() and draw:
                self.draw_on_frame(int(center[i][0]), int(center[i][1]), height[i])
        return height

    def frame_delay_adjust(self):
        if self.frame_count > 3:
            self.frame_window.append(self.frame)
            self.frame = self.frame_window[0]
            self.frame_window = self.frame_window[1:]
        else:
            self.frame_window.append(self.frame)

    def run(self, frame_skip=0, save_frames=False, romp_renderer=False):
        """
        Runs 3D human model (ROMP) on each frame update obtained from ZED 2 left camera
        Returns:
            ret: Frame update flag
            romp_dict: Dictionary of parameters obtained from 3D human model
            zed_xyz: Real XYZ for each person (Nx3 where N is number of persons in frame)

        """
        ret = self.zed_cam.request_frame_update()
        if self.zed_cam.frame_number % (frame_skip + 1) != 0 and frame_skip != 0:
            return ret, None
        if ret:
            self.frame = self.zed_cam.fetch_left_frame()
            left_frame_rgb = cv2.cvtColor(self.frame[:, :, :3], cv2.COLOR_RGB2BGR)
            romp_dict = self.human3d.process_frame(left_frame_rgb)
            self.frame_delay_adjust()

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

            scale_factor = self.model_scale_factor(
                romp_dict["pj2d"],
                romp_dict["joints_3d"],
                romp_dict["cam"][:, 0],
                draw=False,
            )

            romp_dict["verts"] = self.adjust_vertices(
                romp_dict["verts"], scale_factor, zed_xyz
            )
            # self.vertices_height(romp_dict["verts"], center)
            self.get_mid_marker_pt(romp_dict["pj2d"], draw=True)

            self.display_outputs_frames(romp_3d_ZED_xyz=True, ZED_frames=True)
            if save_frames:
                self.frames_zed.append(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
                self.frames_3d.append(self.human3d.frame_3d[:, :, ::-1])

            human3d_output = {
                "id": self.ids_to_str(romp_dict["id"]),
                "vertices": romp_dict["verts"],
                "positions": zed_xyz,
                "deleted_ids": self.ids_to_str(romp_dict["deleted_ids"]),
            }
            self.frame_count += 1
        else:
            # No human model from ROMP
            human3d_output = {
                "id": [],
                "vertices": np.array([]),
                "positions": np.array([]),
                "deleted_ids": [],
            }

        return ret, human3d_output

    def save_frames_data(self, stop_frame, output):
        self.frames_data_list.append(output)
        if self.frame_count == stop_frame:
            with open("/home/ahmed/projects/zed2_stream.pkl", "wb") as file:
                pickle.dump(self.frames_data_list, file)
            self.frames_data_list = []
        print(self.frame_count)

    def get_mid_marker_pt(self, joint_2d, draw=True):
        mid_marker_pt = np.empty((len(joint_2d), 2))
        for i in range(len(joint_2d)):
            point = [
                int(((joint_2d[i][12][0] + 1) / 2) * 1024),
                int(((joint_2d[i][12][1] + 1) / 2) * 1024),
            ]
            x, y = self.coordinates_convert(self.frame.shape, point[0], point[1])
            if self.frame.shape[1] > x >= 0 and self.frame.shape[0] > y >= 0:
                mid_marker_pt[i][0] = x
                mid_marker_pt[i][1] = y
                if draw:
                    self.draw_on_frame(x, y, "")
        return mid_marker_pt

    def xyz_3d_frame(self, romp_dict, zed_xyz, draw=True):
        for i in range(len(romp_dict["pj2d"])):
            point1 = [
                int(((romp_dict["pj2d"][i][12][0] + 1) / 2) * 1024),
                int(((romp_dict["pj2d"][i][12][1] + 1) / 2) * 1024),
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
                    markerSize=10,
                    thickness=2,
                    line_type=cv2.LINE_AA,
                )
                xyz = ["x", "y", "z"]
                for j in range(3):
                    self.human3d.frame_3d = cv2.putText(
                        self.human3d.frame_3d,
                        "%s: %0.3f" % (xyz[j], zed_xyz[i][j]),
                        (x - 15, y + 20 + (10 * j)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (255, 0, 0),
                        1,
                        cv2.LINE_AA,
                    )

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


if __name__ == "__main__":
    root_dir = os.path.dirname(__file__)

    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

    con = RompConnector(
        config_path="human_3d/ROMP/src/configs/video.yml", romp_visualizer=True
    )
    ret = True
    while ret:
        ret, human3d_output = con.run(2, save_frames=True, romp_renderer=True)
        # con.plot_xyz_values(human3d_output)
        print(con.frame_count)
    con.save_video_frames("/home/ahmed/projects/")
    # con.save_frames_video()
