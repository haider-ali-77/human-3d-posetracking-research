import panda3d.core
from direct.fsm.FSM import FSM
from direct.task import TaskManagerGlobal
from envcore.camera_controllers import OrbitalController

from human_3d.panda3d_compat import ROMPPandaRenderer
from human_3d.zed2 import RompConnector, run_mode

from scipy.spatial.transform import Rotation


class MainFSM(FSM):
    # def __init__(self,panda_app):
    #     super(FSM,self).__init__()
    #     self.panda_app = panda_app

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
        self.zed_camera_node.setPos(367, 90, 0)

        self.dr = panda_app.camNode.getDisplayRegion(0)
        self.dr.setActive(1)
        self.dr.setCamera(self.zed_camera_node)

        # self.zed_cam = zed2.CamConnector()

        self.zed_cam_quart = None
        self.zed_cam_translation = None
        TaskManagerGlobal.taskMgr.add(self.zed_cam_follow_task, "zed_cam_follow")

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

    def enterZEDHuman(self, panda_app, zed_cam_conn=None):
        print("Entering ZED Human State")
        self.zed_romp_con = RompConnector(
            zed_cam=zed_cam_conn,
            config_path="human_3d/ROMP/src/configs/video.yml",
            romp_visualizer=False,
            run_mode=run_mode.LIVE,
            svo_path="svo_data/ZED/walk_3.svo",
            saved_frames_path="frames_walk_3.pkl",
            romp_data_path="romp_walk_3.pkl",
            # svo_path="svo_data/ZED/HD720_SN23261742_15-49-33.svo",
            # romp_data_path="svo_data/romp_data_HD720_SN23261742_15-49-33_all_joints.pkl",
            # saved_frames_path="svo_data/frames_HD720_SN23261742_15-49-33.pkl",
        )
        self.romp_render = ROMPPandaRenderer(
            panda_app=panda_app,
            project_root=".",
            default_texture_path="human_3d/ROMP/models/smpl/texture_dot.jpg",
        )
        camera_info = self.zed_romp_con.zed_cam.get_zed_params_left()
        self.romp_render.set_cam_parameters(camera_info)
        # pos, quat = self.zed_romp_con.zed_cam.get_cam_pose()
        # self.romp_render.set_zed_cam_node_pose(pos, quat)

        # panda_app.camera.setPos(0, 100, 0)
        panda_app.taskMgr.setupTaskChain("romp", numThreads=1)
        # panda_app.camera.setPos(100, 100, 0)
        panda_app.taskMgr.add(self.zed_human_task, "romp_render", taskChain="romp-")

        # ###
        self.romp_render.models_node.setScale(1.6, 1.6, 1.6)
        self.romp_render.models_node.setPos(
            self.romp_render.panda_app.render, (-367, 70, 5)
        )
        self.romp_render.models_node.setPos(self.romp_render.models_node, 0, 0, 5)
        # self.romp_render.models_node.setH(self.romp_render.models_node, -70)

    def exitZEDHuman(self):
        print("Exiting ZED Human State")

    def zed_human_task(self, task):

        # pos, quat = self.zed_romp_con.zed_cam.get_cam_pose()
        # self.romp_render.set_zed_cam_node_pose(pos, quat)
        ret, romp_out = self.zed_romp_con.run(
            frame_skip=0,
            save_frames=False,
            save_frame_path="frames_walk_3.pkl",
            save_romp_data=False,
            save_romp_path="romp_walk_3.pkl",
        )
        # ret, romp_out = zed_romp_con.run_from_file()

        if romp_out is not None:
            if romp_out["vertices"].ndim >= 2:
                self.romp_render.process_single_frame(romp_out)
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

            self.zed_cam_translation, self.zed_cam_quart = self.zed_cam.get_cam_pose()
            self.zed_cam_translation *= 10
            self.zed_camera_node.setPos(
                self.zed_cam_translation[0] + -367,
                -self.zed_cam_translation[2] + 70,
                self.zed_cam_translation[1] + 0,
            )
            self.zed_camera_node.setY(self.zed_camera_node, 10)

            zed_orient = Rotation.from_quat(self.zed_cam_quart)
            zed_orient = zed_orient.as_euler("zxy", degrees=True)

            # plquat = panda3d.core.LQuaternion(*self.zed_cam_quart)
            # self.zed_camera_node.setQuat(plquat)

            self.zed_camera_node.setHpr(zed_orient[0], zed_orient[1], -zed_orient[2])
            # self.zed_camera_node.setHpr(*zed_orient)

            self.zed_camera_node.setP(self.zed_camera_node, 90)
            # self.zed_camera_node.setH(180)
            # # self.camera.set

        return task.cont
