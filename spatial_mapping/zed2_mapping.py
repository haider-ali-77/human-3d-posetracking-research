import time
import os

import pyzed.sl as sl
import spatial_mapping.viewer as gl
from spatial_mapping.utils import temporary_folder_creator
import GUI.filehandler


class DedicatedSpatialMapper:
    def __init__(self, zed=None, svo_filepath=None):
        print("Running Spatial Mapping sample ... Press 'q' to quit")
        self.exit_loop = False
        # Create a Camera object
        if zed is None:
            self.zed = sl.Camera()
        else:
            self.zed = zed

        # Create a InitParameters object and set configuration parameters
        self.init_params = sl.InitParameters()
        self.init_params.camera_resolution = sl.RESOLUTION.HD720  # Use HD720 video mode
        self.init_params.coordinate_units = sl.UNIT.METER  # Set coordinate units
        self.init_params.coordinate_system = (
            sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
        )  # OpenGL coordinates

        # If applicable, use the SVO given as parameter
        # Otherwise use ZED live stream
        if svo_filepath is not None:
            filepath = svo_filepath
            print("Using SVO file: {0}".format(filepath))
            self.init_params.set_from_svo_file(filepath)

        # Open the camera
        status = self.zed.open(self.init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            print(repr(status))
            self.exit_loop = True

        # Get camera parameters
        self.camera_parameters = (
            self.zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        )

        self.pymesh = sl.Mesh()  # Current incremental mesh
        self.image = sl.Mat()  # Left image from camera
        self.pose = sl.Pose()  # Camera pose tracking data

        self.spatial_mapping_parameters = sl.SpatialMappingParameters(save_texture=True)
        self.tracking_state = sl.POSITIONAL_TRACKING_STATE.OFF
        self.mapping_state = sl.SPATIAL_MAPPING_STATE.NOT_ENABLED

        self.mapping_activated = False
        self.last_call = time.time()  # Timestamp of last mesh request

        # Enable positional tracking
        err = self.zed.enable_positional_tracking()
        if err != sl.ERROR_CODE.SUCCESS:
            print(repr(err))
            self.exit_loop = True

        # Set runtime parameters
        self.runtime = sl.RuntimeParameters(enable_depth=True)
        self.data_freed = False

    def init_viewer(self):
        self.viewer = gl.GLViewer()
        self.viewer.init(self.camera_parameters, self.pymesh)

    def continue_loop(self):
        return self.viewer.is_available() and not self.exit_loop

    def free(self):
        if not self.data_freed:
            self.data_freed = True
            self.image.free(memory_type=sl.MEM.CPU)
            self.pymesh.clear()
            # Disable modules and close camera
            self.zed.disable_spatial_mapping()
            self.zed.disable_positional_tracking()
            self.zed.close()

    def __del__(self):
        self.free()

    def run(self):

        # Grab an image, a RuntimeParameters object must be given to grab()
        if self.zed.grab(self.runtime) == sl.ERROR_CODE.SUCCESS:
            # Retrieve left image
            self.zed.retrieve_image(self.image, sl.VIEW.LEFT)
            # Update pose data (used for projection of the mesh over the current image)
            tracking_state = self.zed.get_position(self.pose)

            if self.mapping_activated:
                self.mapping_state = self.zed.get_spatial_mapping_state()
                # Compute elapsed time since the last call of Camera.request_spatial_map_async()
                duration = time.time() - self.last_call
                # Ask for a mesh update if 500ms elapsed since last request
                if duration > 0.5 and self.viewer.chunks_updated():
                    self.zed.request_spatial_map_async()
                    self.last_call = time.time()

                if (
                    self.zed.get_spatial_map_request_status_async()
                    == sl.ERROR_CODE.SUCCESS
                ):
                    self.zed.retrieve_spatial_map_async(self.pymesh)
                    self.viewer.update_chunks()

            change_state = self.viewer.update_view(
                self.image, self.pose.pose_data(), tracking_state, self.mapping_state
            )

            if change_state:
                if not self.mapping_activated:

                    init_pose = sl.Transform()
                    self.zed.reset_positional_tracking(init_pose)

                    # Configure spatial mapping parameters
                    self.spatial_mapping_parameters.resolution_meter = (
                        sl.SpatialMappingParameters().get_resolution_preset(
                            sl.MAPPING_RESOLUTION.MEDIUM
                        )
                    )
                    self.spatial_mapping_parameters.use_chunk_only = True
                    self.spatial_mapping_parameters.save_texture = (
                        True  # Set to True to apply texture over the created mesh
                    )
                    self.spatial_mapping_parameters.map_type = sl.SPATIAL_MAP_TYPE.MESH

                    # Enable spatial mapping
                    self.zed.enable_spatial_mapping(self.spatial_mapping_parameters)

                    # Clear previous mesh data
                    self.pymesh.clear()
                    self.viewer.clear_current_mesh()

                    # Start timer
                    self.last_call = time.time()

                    self.mapping_activated = True
                else:
                    # Extract whole mesh
                    self.zed.extract_whole_spatial_map(self.pymesh)

                    filter_params = sl.MeshFilterParameters()
                    filter_params.set(sl.MESH_FILTER.MEDIUM)
                    # Filter the extracted mesh
                    self.pymesh.filter(filter_params, True)
                    self.viewer.clear_current_mesh()

                    # If textures have been saved during spatial mapping, apply them to the mesh
                    if self.spatial_mapping_parameters.save_texture:
                        print(
                            "Save texture set to : {}".format(
                                self.spatial_mapping_parameters.save_texture
                            )
                        )
                        self.pymesh.apply_texture(sl.MESH_TEXTURE_FORMAT.RGB)

                    # Save mesh as an obj file
                    filehandler_ui = GUI.filehandler.FileSavePopup("Save Mesh File")
                    filepath_uival = None
                    while filehandler_ui.continue_loop():
                        filepath_uival = filehandler_ui.update()

                    if filepath_uival is None:
                        folderpath = temporary_folder_creator(
                            "zed2_dedicated_mesh_data"
                        )
                        filepath = os.path.join(folderpath, "mesh")
                    else:
                        filepath = filepath_uival
                    status = self.pymesh.save(filepath)
                    if status:
                        print("Mesh saved under " + filepath)
                    else:
                        print("Failed to save the mesh under " + filepath)

                    self.mapping_state = sl.SPATIAL_MAPPING_STATE.NOT_ENABLED
                    self.mapping_activated = False


if __name__ == "__main__":
    mapper = DedicatedSpatialMapper()
    mapper.init_viewer()
    while mapper.continue_loop():
        mapper.run()
    mapper.free()
