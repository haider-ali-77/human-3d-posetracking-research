import logging
import sys

import numpy as np

import cv2
import pyzed.sl as sl


class CamConnector:
    """
    A more pythonic wrapper for the zed 2 python API. This is a simple class for quickly connecting
    and getting data from the ZED 2 cameras.
    """

    def __init__(
        self,

        depth_confidence_threshold=100,
        depth_texture_confidence_threshold=100,
        init_params_dict={},
        spatial_mapping_prameters={},
        svo_filepath=None,
        camera_index=None,
        camera_serial=None,
    ):
        """
        A more pythonic wrapper for the zed 2 python API. This is a simple class for quickly
        connecting and getting data from the ZED 2 cameras.

        Usage:

        conn = CamConnector()

        while conn.request_frame_update(): # always call this to update to next frame

            conn.fetch_left_frame()#... and so on




        :param depth_confidence_threshold: Threshold to reject depth values based on their
        confidence.
            Each depth pixel has a corresponding confidence. (MEASURE.CONFIDENCE)
            A lower value means more confidence
            and precision (but less density). An upper value reduces filtering
            (more density, less certainty).
            - setConfidenceThreshold(100) will allow values from 0 to 100. (no filtering)
            - setConfidenceThreshold(90) will allow values from 10 to 100.
            (filtering lowest confidence values)
            - setConfidenceThreshold(30) will allow values from 70 to 100.
            (keeping highest confidence values and
            lowering the density of the depth map)  The value should be in [1,100].
            By default, the confidence threshold is set at 100,
             meaning that no depth pixel will be rejected.

        :param depth_texture_confidence_threshold: Threshold to reject depth values based on their
            texture confidence.
            A lower value means more confidence and precision (but less density).
            An upper value reduces filtering (more density, less certainty).
            The value should be in [1,100].
            By default, the confidence threshold is set at 100,
            meaning that no depth pixel will be rejected.

        :param init_params_dict: a parameter dictionary (sl.InitParameters) to initialize
            the zed2 camera.
            Leave empty to use default values
        :param spatial_mapping_prameters: a dictionary of zed 2 spatial mapping parameters
            (sl.SpatialMappingParameters).
            Leave empty to use default values
        """

        default_init_params_dict = {
            "camera_resolution": sl.RESOLUTION.HD720,
            "camera_fps": 60,
            "coordinate_system": sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP,
            "coordinate_units": sl.UNIT.METER,
        }
        default_init_params_dict.update(init_params_dict)
        init_params = sl.InitParameters(**default_init_params_dict)
        if svo_filepath is not None:
            filepath = svo_filepath
            print("Using SVO file: {0}".format(filepath))
            init_params.set_from_svo_file(filepath)
        default_spatial_mapping_prameters = {"save_texture": True}
        default_spatial_mapping_prameters.update(spatial_mapping_prameters)
        mapping_params = sl.SpatialMappingParameters(
            **default_spatial_mapping_prameters
        )

        self.filter_params = sl.MeshFilterParameters()
        self.filter_params.set(sl.MESH_FILTER.LOW)

        zed = self.zed = sl.Camera()
        cameras = self.zed.get_device_list()
        camera_serials = [camera.serial_number for camera in cameras]
        self.camera_serials = camera_serials
        if len(camera_serials)>0:
            if camera_serial is not None:
                init_params.set_from_serial_number(camera_serial)
            elif camera_index is  not None:
                init_params.set_from_camera_id(camera_index)

        err = zed.open(init_params)
        if err != sl.ERROR_CODE.SUCCESS:
            print(err)

        tracking_parameters = sl.PositionalTrackingParameters()
        zed.enable_positional_tracking(tracking_parameters)
        zed.enable_spatial_mapping(mapping_params)

        self.runtime_parameters = sl.RuntimeParameters(
            confidence_threshold=depth_confidence_threshold,
            texture_confidence_threshold=depth_texture_confidence_threshold,
            measure3D_reference_frame=sl.REFERENCE_FRAME.WORLD,
            sensing_mode=sl.SENSING_MODE.STANDARD,
        )
        self.left_image_mat = sl.Mat()
        self.right_image_mat = sl.Mat()
        self.depth_mat = sl.Mat()
        self.point_cloud_mat = sl.Mat()
        self.disparity_mat = sl.Mat()
        self.mesh = sl.Mesh()
        self.zed_pose = sl.Pose()
        self.depth_data = None
        self.left_frame = None
        self.right_frame = None
        self.point_cloud_data = None
        self.frame_number = 0

        self.data_indices = {"point_cloud": self.frame_number}
    @property
    def cam_list(self):

        # serials = [cam.serial_number for cam in self.zed.get_device_list()]
        return self.camera_serials
    @property
    def serial_number(self):
        return self.zed.get_camera_information().serial_number
    def request_frame_update(self):
        """
        Call this function to request next frame update. Typical cameras have only one frame
        but ZED 2 has multiple
        frames therefore the functionality of requesting updates and receving data is separated


        :return: True if request was successful, False otherwise.
        """
        if self.zed.grab(self.runtime_parameters) == sl.ERROR_CODE.SUCCESS:
            self.frame_number += 1
            return True
        else:
            return False

    def get_cam_pose(self):
        """
        Returns the complete camera pose wrt to world coordinates


        :return: Tupele of translation (x,y,z) and quaternion (4 vec)
        """
        self.zed.get_position(self.zed_pose, sl.REFERENCE_FRAME.WORLD)
        translation = sl.Translation()
        self.zed_pose.get_translation(translation)
        quartenion = sl.Orientation()
        self.zed_pose.get_orientation(quartenion)

        return translation.get(), quartenion.get()

    def fetch_left_frame(self):
        """
        Fetches the frame from left lens of the camera.


        :return: BGR Numpy array of left frame
        """
        self.zed.retrieve_image(self.left_image_mat, sl.VIEW.LEFT)
        self.left_frame = self.left_image_mat.get_data()
        return self.left_frame

    def fetch_depth_data(self):
        """
        Fetches the depth data in meters

        :return: depth (Z) numpy array
        """
        self.zed.retrieve_measure(self.depth_mat, sl.MEASURE.DEPTH)
        self.depth_data = self.depth_mat.get_data()
        return self.depth_data

    def fetch_disparity_data(self):
        """
        fetches the disparity data in 1/meters

        :return: disparity (1/Z) numpy array
        """
        self.zed.retrieve_measure(self.disparity_mat, sl.MEASURE.DISPARITY)
        self.disparity_data = self.disparity_mat.get_data()
        return self.disparity_data

    def fetch_point_cloud_mat(self) -> sl.Mat():
        """
        fetch the point cloud matrix cantaining XYZ coordinates from ZED2

        :return: Point cloud matrix
        """
        if self.data_indices["point_cloud"] != self.frame_number:
            self.zed.retrieve_measure(self.point_cloud_mat, sl.MEASURE.XYZ)
            self.data_indices["point_cloud"] = self.frame_number

        return self.point_cloud_mat

    def fetch_point_cloud_data(self):
        """
        Gets the point cloud numpy array

        :return:
        """
        self.point_cloud_data = self.fetch_point_cloud_mat().get_data()
        return self.point_cloud_data

    def get_XYZ(self, x, y):
        """
        Get real X,Y,Z coordinates w.r.t camera frame in meters. X,Y,Z can contain np.nan
        if we are not confident of the value of depth

        :param x: x pixel of image
        :param y: y pixel of image
        :return: (X,Y,Z) in meters
        """
        self.fetch_point_cloud_mat()
        ret, point3d = self.point_cloud_mat.get_value(x, y)

        return point3d[0], point3d[1], point3d[2]

    def fetch_right_frame(self):
        """
        fetches frame from the right lens

        :return: BGR numpy array
        """
        self.zed.retrieve_image(self.right_image_mat, sl.VIEW.RIGHT)
        self.right_frame = self.right_image_mat.get_data()
        return self.right_frame

    def request_spatial_map_update(self):
        """
        Request an update to the spatial map of the world

        :return:
        """
        self.zed.request_spatial_map_async()

    def request_spatial_map_update_with_delay(self, frame_delay=0):
        """
        spatial map update request with delay

        :param frame_delay: Number of frames to add delay for
        :return: True if map updated
        """
        if self.frame_number % (frame_delay + 1) == 0:
            self.request_spatial_map_update()
            return True
        else:
            return False

    def apply_mesh_filter(self, frame_delay=0):
        """
        Filter the mesh

        :param frame_delay:
        :return:
        """
        if self.frame_number % (frame_delay + 1) == 0:
            self.mesh.filter(self.filter_params)
            return True
        else:
            return False

    def fetch_spatial_map(self):
        if (
            self.zed.get_spatial_map_request_status_async() == sl.ERROR_CODE.SUCCESS
            and self.frame_number > 0
        ):
            self.zed.retrieve_spatial_map_async(self.mesh)
            return True
        else:
            return False

    def free(self):
        """
        close the camera

        :return:
        """
        self.zed.close()

    def get_zed_params_left(self):
        info = (
            self.zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        )
        return info

    def __del__(self):

        print("zed api closed")


if __name__ == "__main__":

    conn = CamConnector(
        depth_confidence_threshold=200,
        depth_texture_confidence_threshold=200,
        camera_index=0
        # svo_filepath="svo_data/ZED/HD720_SN23261742_10-47-15.svo",
    )

    i = 0
    while conn.request_frame_update():
        # right_frame = conn.fetch_right_frame()
        left_frame = conn.fetch_left_frame()
        depth = conn.fetch_depth_data()
        conn.fetch_disparity_data()
        # conn.request_spatial_map_update_with_delay(30)
        # conn.apply_mesh_filter(frame_delay=60)
        # print(i, conn.fetch_spatial_map())
        # print(conn.get_cam_pose())
        pt3d = conn.get_XYZ(640, 360)
        dist = np.sqrt(pt3d[0] * pt3d[0] + pt3d[1] * pt3d[1] + pt3d[2] * pt3d[2])
        print(dist)
        cv2.circle(left_frame, (640, 360), 10, (255, 255, 0), thickness=2)
        cv2.circle(left_frame, (640, 360), 2, (0, 255, 150), thickness=2)

        cv2.imshow("left", left_frame)
        # cv2.imshow("right", conn.right_frame)
        # cv2.imshow("disparity", conn.disparity_data.astype(np.uint8))
        cv2.imshow("disparity", conn.depth_data / 3)

        cv2.waitKey(1)
        i += 1
    print("Applying Texture")
    conn.mesh.apply_texture()
    print("Saving Mesh ...")
    conn.mesh.save("../models/zed2/mesh")
