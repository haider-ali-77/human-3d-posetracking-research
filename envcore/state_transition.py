import panda3d.core
from direct.fsm.FSM import FSM
from direct.task import TaskManagerGlobal
from envcore.camera_controllers import OrbitalController

from human_3d.panda3d_compat import ROMPPandaRenderer
from human_3d.zed2 import RompConnector, run_mode

from scipy.spatial.transform import Rotation

# from envcore.utils import system_config
from envcore.utils import user_config


class MainFSM(FSM):
    # def __init__(self,panda_app):
    #     super(FSM,self).__init__()
    #     self.panda_app = panda_app

    def enterCallibrationState(self, panda_app, calibration_camera_node):
        print("Entering callibration state")
        self.panda_app = panda_app
        self.dr = self.panda_app.camNode.getDisplayRegion(0)
        self.dr.setActive(1)
        self.dr.setCamera(calibration_camera_node)
        self.panda_app.enableMouse()

    def exitCallibrationState(self):
        print("Exiting callibration state")
        self.dr.setCamera(self.panda_app.cam)

    def enterZedCamControl(self, panda_app, camera, zed_cam_conn):
        # from hardware import zed2
        self.camera = camera
        self.panda_app = panda_app
        self.zed_cam = zed_cam_conn

        self.zed_camera = panda3d.core.Camera("zed_camera")
        self.zed_camera_node = panda_app.render.attachNewNode(self.zed_camera)

        zed_lens_info = self.zed_cam.get_zed_params_left()
        panda_app.set_cam_parameters(
            self.zed_camera, zed_lens_info.v_fov, zed_lens_info.h_fov
        )
        self.zed_camera_node.setName("zed_camera_view")
        self.zed_camera_node.setPos(-367, 90, 100)

        self.dr = panda_app.camNode.getDisplayRegion(0)
        self.dr.setActive(1)
        self.dr.setCamera(self.zed_camera_node)

        # self.zed_cam = zed2.CamConnector()

        self.zed_cam_quart = None
        self.zed_cam_translation = None
        # TaskManagerGlobal.taskMgr.add(self.zed_cam_follow_task, "zed_cam_follow")

    def exitZedCamControl(self):
        print("Exiting Zed Cam Control")
        self.zed_camera_node.removeNode()
        # self.zed_cam.free()
        TaskManagerGlobal.taskMgr.remove("zed_cam_follow")
        self.dr.setCamera(self.panda_app.cam)

    def enterDedicatedSpatialMapping(self):
        if len(TaskManagerGlobal.taskMgr.getTasksNamed("spatial_mapping")) == 0:
            TaskManagerGlobal.taskMgr.add(self.spatial_mapping_task, "spatial_mapping")
            self.spatial_mapping_started = False
        else:
            print("Spatial Mapping Already Running")

    def exitDedicatedSpatialMapping(self):
        print("Exiting Dedicated Spatial Mapper")

    def enterOrbitalCamControl(self, panda_app):
        print("Entering Orbital Cam Controller")
        self.orbital_controller = OrbitalController(panda_app, panda_app.camera)
        self.panda_app = panda_app

    def exitOrbitalCamControl(self):
        print("Exiting Orbital Cam Controller")
        self.orbital_controller.panda_app.taskMgr.remove("cam_control")
        # self.orbital_controller.camera.removeNode()
        self.orbital_controller.cam_pivot.removeNode()
        self.orbital_controller.dummycamnode.removeNode()
        self.orbital_controller.pickerNP.removeNode()
        self.orbital_controller.stopCameraControl()
        del self.orbital_controller

    def enterZEDHuman(self, panda_app, zed_cam_conn=None):
        print("Entering ZED Human State")
        self.zed_cam = zed_cam_conn
        # self.run_mode = run_mode.SAVED_DATA
        if user_config.config["Connector"]["run_mode"] == "LIVE":
            self.run_mode = run_mode.LIVE
        elif user_config.config["Connector"]["run_mode"] == "SVO":
            self.run_mode = run_mode.SVO
        elif user_config.config["Connector"]["run_mode"] == "SVO_SAVED":
            self.run_mode = run_mode.SVO_SAVED
        else:
            self.run_mode = run_mode.SAVED_DATA
        self.zed_romp_con = RompConnector(
            zed_cam=zed_cam_conn,
            config_path="human_3d/ROMP/src/configs/video.yml",
            romp_visualizer=False,
            run_mode=self.run_mode,
            svo_path=user_config.config["Connector"]["svo_file_path"],
            saved_frames_path=user_config.config["Connector"]["load_saved_frames_path"],
            saved_romp_data_path=user_config.config["Connector"][
                "load_model_data_path"
            ],
            # svo_path="svo_data/ZED/expose_test.svo",
            # saved_frames_path="svo_data/saved_frames/expose_test.pkl",
            # romp_data_path="svo_data/saved_romp/expose_test.pkl",
        )
        self.romp_render = ROMPPandaRenderer(
            panda_app=panda_app,
            project_root=".",
            # default_texture_path="human_3d/ROMP/models/smpl/texture_dot.jpg",
            # default_texture_path='models/human/SMPL_sampleTex_m.jpg',
            default_texture_path=None,
            coord_display=user_config.config["Human model"]["coordinates_display"],
        )
        self.romp_render.faces = self.zed_romp_con.get_expose_faces()

        camera_info = zed_cam_conn.get_zed_params_left()
        # self
        # camera_info = self.zed_romp_con.zed_cam.get_zed_params_left()
        self.romp_render.set_cam_parameters(camera_info)

        # pos, quat = self.zed_romp_con.zed_cam.get_cam_pose()
        # self.romp_render.set_zed_cam_node_pose(pos, quat)

        # panda_app.camera.setPos(0, 100, 0)
        panda_app.taskMgr.setupTaskChain("romp", numThreads=1)
        # panda_app.camera.setPos(100, 100, 0)
        panda_app.taskMgr.add(self.zed_human_task, "romp_render", taskChain="romp-")

        # ###
        human_conf = user_config.config["Human model"]
        self.romp_render.node_pos_hpr(
            node=self.romp_render.models_node,
            scale=human_conf.getfloat("model_scale"),
            x=human_conf.getfloat("x_model_node"),
            y=human_conf.getfloat("y_model_node"),
            z=human_conf.getfloat("z_model_node"),
            h=human_conf.getfloat("heading_model_node"),
            p=human_conf.getfloat("pitch_model_node"),
            r=human_conf.getfloat("roll_model_node"),
        )
        # human model minor adjustments:
        if user_config.config["Outdoor"]["model_name"] == "faux_city":
            self.romp_render.models_node.setP(self.romp_render.models_node, -90)
            self.romp_render.models_node.setPos(self.romp_render.models_node, 0, -2, 5)
        if user_config.config["Outdoor"]["model_name"] == "berlin":
            # z is height
            self.romp_render.models_node.setPos(self.romp_render.models_node, 0, 0, 5)
            self.romp_render.models_node.setHpr(self.romp_render.models_node, 0, -90, 0)

    def exitZEDHuman(self):
        print("Exiting ZED Human State")

    def zed_human_task(self, task):

        # pos, quat = self.zed_romp_con.zed_cam.get_cam_pose()
        # self.romp_render.set_zed_cam_node_pose(pos, quat)
        # if self.run_mode == run_mode.LIVE or self.run_mode == run_mode.SVO \
        # and self.zed_cam.request_frame_update():
        con_conf = user_config.config["Connector"]
        ret, romp_out = self.zed_romp_con.run(
            frame_skip=con_conf.getint("frame_skip"),
            save_frames=con_conf.getboolean("save_frames"),
            save_frame_path=con_conf["save_frames_path"],
            # save_frame_path="svo_data/saved_frames/expose_test_without_smooth.pkl",
            save_romp_data=con_conf.getboolean("save_data"),
            save_romp_path=con_conf["save_model_data_path"]
            # save_romp_path="svo_data/saved_romp/expose_test_without_smooth.pkl",
        )
        if romp_out is not None:
            if romp_out["vertices"].ndim >= 2:
                self.romp_render.process_single_frame(romp_out)
                self.romp_render.save_rendered_video(
                    start_frame=0, end_frame=len(self.zed_romp_con.saved_data) - 11
                )
                # self.romp_render.zed_cam_node.setP(180)
        if not ret:
            return task.done
        else:
            return task.again

    def spatial_mapping_task(self, task):
        from spatial_mapping import zed2_mapping

        if not self.spatial_mapping_started:
            self.spatial_mapper = zed2_mapping.DedicatedSpatialMapper()
            self.spatial_mapper.init_viewer()
            self.spatial_mapping_started = True
        if self.spatial_mapper.continue_loop():

            self.spatial_mapper.run()
            return task.cont
        else:
            print("Freed Spatial Mapper")
            self.spatial_mapper.free()
            self.spatial_mapping_started = False

            return task.done

    def zed_cam_follow_task(self, task):
        if self.zed_cam.request_frame_update():

            # self.zed_cam_translation, self.zed_cam_quart = self.zed_cam.get_cam_pose()
            # self.zed_cam_translation *= 10
            # self.camera.setPos(*self.zed_cam_translation)
            # plquat = panda3d.core.LQuaternion(*self.zed_cam_quart)
            # self.camera.setQuat(plquat)
            # self.camera.setP(90)
            # self.camera.setH(180)
            # # self.camera.set

            zed_conf = user_config.config["ZED"]

            self.zed_cam_translation, self.zed_cam_quart = self.zed_cam.get_cam_pose()
            self.zed_cam_translation *= zed_conf.getfloat("translation_scale")
            self.zed_camera_node.setPos(
                self.zed_cam_translation[0] + zed_conf.getfloat("x_initial"),
                -self.zed_cam_translation[2] + zed_conf.getfloat("y_initial"),
                self.zed_cam_translation[1] + zed_conf.getfloat("z_initial"),
            )

            zed_orient = Rotation.from_quat(self.zed_cam_quart)
            zed_orient = zed_orient.as_euler("zxy", degrees=True)

            # plquat = panda3d.core.LQuaternion(*self.zed_cam_quart)
            # self.zed_camera_node.setQuat(plquat)

            self.zed_camera_node.setHpr(
                zed_orient[0] + zed_conf.getfloat("heading_initial"),
                zed_orient[1] + zed_conf.getfloat("pitch_initial"),
                -zed_orient[2] + zed_conf.getfloat("roll_initial"),
            )
            # self.zed_camera_node.setHpr(*zed_orient)

            # self.zed_camera_node.setH(180)
            # # self.camera.set

            # minor adjustments:
            if user_config.config["Outdoor"]["model_name"] == "fauz_city":
                self.zed_camera_node.setP(self.zed_camera_node, 90)
                self.zed_camera_node.setY(self.zed_camera_node, 10)

        return task.cont
