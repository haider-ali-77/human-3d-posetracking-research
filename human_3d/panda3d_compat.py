from typing import Dict
import pickle
import os
import logging
import panda3d.core
import numpy as np
from direct.showbase.ShowBase import ShowBase
from envcore import pymesh
from envcore import utils
import math

from scipy.spatial.transform import Rotation

# import time

import cv2
from panda3d.core import loadPrcFileData

loadPrcFileData("", "win-size 820 500")
loadPrcFileData("", "coordinate-system yup-right")
loadPrcFileData("", "framebuffer-multisample 1")


class ROMPPandaRenderer:
    text_box: Dict[str, utils.TextBox]

    def __init__(
        self,
        panda_app: ShowBase,
        project_root=".",
        smpl_neutral_path="human_3d/ROMP/models/smpl/SMPL_NEUTRAL.pkl",
        uv_path="human_3d/ROMP/models/smpl/uv_table.npy",
        default_texture_path="human_3d/ROMP/models/smpl/SMPL_sampleTex_m.jpg",
    ):
        """
        Class to connect and render ROMP models in panda3d environment
        Args:
            panda_app: ShowBase
            project_root: Project root directory
            smpl_neutral_path: SMPL neutral body path
            uv_path: Path for SMPL UV table
            default_texture_path:

        """
        self.node_name_prefix = "human_romp"
        self.zed_axis = panda_app.render.attach_new_node("zed_cam_root_node")
        self.zed_cam_node = panda_app.render.attach_new_node("zed_cam_dummy_node")
        self.zed_lens = panda3d.core.MatrixLens()
        # self.models_node = self.zed_cam_node.attachNewNode(self.node_name_prefix)
        self.models_node = panda_app.render.attachNewNode(self.node_name_prefix)

        self.human_meshes = {}  # id:mesh
        #: :type: Dict['str':utils.TextBox]
        self.text_box = {}
        self.faces = self.get_romp_faces(os.path.join(project_root, smpl_neutral_path))
        self.uv = self.get_romp_uv(os.path.join(project_root, uv_path))
        if default_texture_path is not None:
            self.default_texture = panda_app.loader.loadTexture(
                os.path.join(project_root, default_texture_path),
            )
            if self.default_texture is None:
                logging.info("Couldn't Load Default Texture")
        else:
            self.default_texture = None
        self.panda_app = panda_app
        # base.cam.lookAt(base.camera)
        self.updated_cam_lookat = False
        self.call_add_mesh_once = True
        # panda_app.cam.lookAt(0,0,0)
        # self.fix_zed_axis_node(self.models_node)

        self.cam_positions = []
        self.cam_angles = []
        self.cam_positions_loaded = None
        self.cam_angles_loaded = None
        # self.load_cam_pos_angle(pos_path="svo_data/demo_camera/cam_positions.pkl",
        #                         angle_path="svo_data/demo_camera/cam_angles.pkl")
        self.processed_frame_count = 0

        # self.zed_cam_node.setPos(0,0,0)

        # panda_app.camera.setPos(self.zed_cam_node, 0, 0, 0)

        ###
        self.models_node.setHpr(self.zed_cam_node, 180, -90, 180)
        # self.zed_cam_node.setP(180)
        ###

        # street view demo adjustments

    def load_cam_pos_angle(self, pos_path, angle_path):
        with open(pos_path, "rb") as file:
            self.cam_positions_loaded = pickle.load(file)
        with open(angle_path, "rb") as file:
            self.cam_angles_loaded = pickle.load(file)

    def set_cam_parameters(self, info):
        # None
        # self.panda_app.camLens.setNearFar(2/1000, 100)
        # self.panda_app.camLens.setFov(info.h_fov, info.v_fov)
        # print(info.h_fov, info.v_fov)
        # self.panda_app.camLens.setFocalLength(2.12)
        # self.panda_app.camLens.setAspectRatio(info.image_size.width / info.image_size.height)

        # ###############################
        projection = panda3d.core.LMatrix4()
        zfar = 1000
        znear = 0.5
        fov_y = info.v_fov * np.pi / 180
        fov_x = info.h_fov * np.pi / 180
        projection.setCell(0, 0, 1.0 / math.tan(fov_x * 0.5))
        projection.setCell(1, 1, 1.0 / math.tan(fov_y * 0.5))
        projection.setCell(2, 2, -(zfar + znear) / (zfar - znear))
        projection.setCell(2, 3, -1.0)
        projection.setCell(3, 2, -(2.0 * zfar * znear) / (zfar - znear))
        projection.setCell(3, 3, 0)

        self.zed_lens.setUserMat(projection)
        self.panda_app.cam.node().setLens(self.zed_lens)
        # ################################

    def fix_zed_axis_node(self, node):
        node.setR(180)
        node.setH(180)

    def fix_zed_axis(self):
        self.fix_zed_axis_node(self.zed_axis)
        self.fix_zed_axis_node(self.panda_app.cam)

    def read_romp_neutral(self, pkl_path):
        with open(pkl_path, "rb") as pfile:
            smpl_neutral = pickle.load(pfile, encoding="latin1")
        return smpl_neutral

    def get_romp_faces(self, pkl_path):
        smpl_neutral = self.read_romp_neutral(pkl_path)
        faces = smpl_neutral["f"]
        return faces

    def get_romp_uv(self, uv_path):
        uv = np.load(uv_path)
        return uv

    def update_mesh(self, id, vertices, position, global_orient, joint_3d):
        # vertices = self.reduce_poly(vertices)
        self.human_meshes[id].update_model(vertices=vertices)
        self.text_box[id].put_3d_coords(*position)
        # height = abs(vertices.max()-vertices.min())
        # height = joint_3d[15][1]

    def set_position(self, id, x, y, z):
        # self.human_meshes[id].render_node.setPos(x, -(y - 0.5), z + 0.4)
        self.human_meshes[id].render_node.setPos(x, y, z + 0.4)

    def text_box_adjust(self, id, global_orient, joint_3d):
        angles = Rotation.from_rotvec(global_orient)
        angles_euler = angles.as_euler("yxz", degrees=True)
        text_node = self.text_box[id].get_node()
        text_node.setPos(self.human_meshes[id].render_node, *joint_3d[15])
        text_node.setHpr(-angles_euler[0], -angles_euler[1], angles_euler[2])
        text_node.setY(text_node, 0.6)

        ###
        text_node.setY(text_node, 0.5)
        ###

        # if height is None:
        #     height = -1.2
        # global_orient = global_orient * 180 / np.pi
        # # self.text_box[id].get_node().setHpr(-global_orient[2],
        # -global_orient[1], -global_orient[0])
        #
        # if height is  None:
        #     height = -1.2
        # text_node = self.text_box[id].get_node()
        # text_node.setPos(0,-height*0.75,-0.05)
        # text_node.setP(180)
        # new_text_rot_angle = -global_orient[2] / 4
        # get_unit_coords = lambda angle: np.array([np.cos(angle), np.sin(angle)])
        # # dist = np.linalg.norm(
        # get_unit_coords(new_text_rot_angle)-get_unit_coords(text_node.getH()))
        # dist = abs(text_node.getH() - new_text_rot_angle)
        # print(dist)
        # if dist < 2 or text_node.getH() == 0:
        #     text_node.setH(new_text_rot_angle)
        # # self.text_box[id].get_node().set
        # # self.text_box[id].get_node().setHpr(self.text_box[id].get_node(), 180, 0, 0)
        # # self.text_box[id].get_node().setBillboardAxis()

    def reduce_poly(self, vertices):
        import trimesh

        tex_vis = trimesh.visual.TextureVisuals(uv=self.uv, image=None)
        tmesh = trimesh.Trimesh(vertices, self.faces, visual=tex_vis)
        # face_count = len(self.faces)
        s_tmesh = tmesh.simplify_quadratic_decimation(5000)
        self.faces = s_tmesh.faces
        return s_tmesh.vertices

    def human_model_light(self, id):
        light1 = panda3d.core.PointLight("pointLight")
        # light = panda3d.core.AmbientLight("ambientLight")
        light1.setColor((1, 1, 1, 1))
        light1.attenuation = (1, 0, 1)
        light_node1 = self.human_meshes[id].render_node.attachNewNode(light1)
        light_node1.setY(4)
        self.human_meshes[id].render_node.setLight(light_node1)
        # self.panda_app.render.setLight(light_node)

        light2 = panda3d.core.PointLight("pointLight")
        # light = panda3d.core.AmbientLight("ambientLight")
        light2.setColor((1, 1, 1, 1))
        light2.attenuation = (1, 0, 1)
        light_node2 = self.human_meshes[id].render_node.attachNewNode(light2)
        light_node2.setX(1.5)
        self.human_meshes[id].render_node.setLight(light_node2)

        light3 = panda3d.core.PointLight("pointLight")
        # light = panda3d.core.AmbientLight("ambientLight")
        light3.setColor((1, 1, 1, 1))
        light3.attenuation = (1, 0, 1)
        light_node3 = self.human_meshes[id].render_node.attachNewNode(light3)
        light_node3.setX(-1.5)
        self.human_meshes[id].render_node.setLight(light_node3)

        light4 = panda3d.core.PointLight("pointLight")
        # light = panda3d.core.AmbientLight("ambientLight")
        light4.setColor((1, 1, 1, 1))
        light4.attenuation = (1, 0, 1)
        light_node4 = self.human_meshes[id].render_node.attachNewNode(light4)
        light_node4.setZ(1.5)
        self.human_meshes[id].render_node.setLight(light_node4)

        light5 = panda3d.core.PointLight("pointLight")
        # light = panda3d.core.AmbientLight("ambientLight")
        light5.setColor((1, 1, 1, 1))
        light5.attenuation = (1, 0, 1)
        light_node5 = self.human_meshes[id].render_node.attachNewNode(light5)
        light_node5.setZ(-1.5)
        self.human_meshes[id].render_node.setLight(light_node5)

    def add_mesh(self, id: str, vertices, position, global_orient, joint_3d):
        node_name = self.node_name_prefix + "_" + str(id)
        # vertices = self.reduce_poly(vertices)
        self.human_meshes[id] = pymesh.OnlineMeshPanda(
            faces=self.faces, initial_vertices=vertices, node_name=node_name, uv=self.uv
        )

        matte_material = panda3d.core.Material()
        matte_material.setShininess(10.0)

        self.text_box[id] = utils.TextBox(scale=(0.12, 0.1, 0.008))
        # node_path = self.models_node.attachNewNode(self.human_meshes[id].node)
        dummy_model_node = self.models_node.attachNewNode("model_dummy_node")
        node_path = dummy_model_node.attachNewNode(self.human_meshes[id].node)
        self.human_meshes[id].render_node = node_path
        # self.human_meshes[id].render_node.setHpr(
        #     self.human_meshes[id].render_node, 0, 0, 0
        # )
        self.human_meshes[id].render_node.setP(self.human_meshes[id].render_node, 0)
        self.human_meshes[id].render_node.setH(self.human_meshes[id].render_node, 0)

        if self.default_texture is not None:
            self.human_meshes[id].render_node.setTexture(self.default_texture)
        # self.human_meshes[id].render_node.setMaterial(matte_material)

        # model light
        self.human_model_light(id)

        self.text_box[id].put_3d_coords(*position)
        self.text_box[id].get_node().reparentTo(dummy_model_node)

        # if not self.updated_cam_lookat:
        #     self.panda_app.camera.lookAt(node_path)
        #     self.updated_cam_lookat = True

    def set_cam_pose(self, position, quaternion):
        self.set_node_pose(self.panda_app.cam, position, quaternion)
        # self.panda_app.camera.lookAt(self.models_node)

    def set_zed_cam_node_pose(self, position, quaternion):
        self.set_node_pose(
            self.zed_cam_node, (position[0], position[1], position[2]), quaternion
        )

    def set_zed_cam_node_pose_wrt_node(self, parent_node, position, quaternion):
        node = self.zed_cam_node
        pos = parent_node.getPos()
        pos[0] = pos[0] + position[0]
        pos[1] = pos[1] + position[1]
        pos[2] = pos[2] + position[2]
        node.setPos(pos)
        plquat = panda3d.core.LQuaternion(*quaternion)
        node.setQuat(plquat)

    def set_node_pose(self, node, position, quaternion):
        node.setPos(*position)
        plquat = panda3d.core.LQuaternion(*quaternion)
        node.setQuat(plquat)

    def remove_mesh(self, id: str):
        try:
            self.human_meshes[id].render_node.removeNode()
            self.human_meshes.pop(id)
            logging.info(f"id removed: {id}")
            print("id removed")
        except (ValueError, Exception):
            pass_statement()

    def remove_text_box(self, id: str):
        try:
            self.text_box[id].get_node().removeNode()
            self.text_box.pop(id)
            # logging.info(f'id removed: {id}')
            print("id removed")
        except (ValueError, Exception):
            pass_statement()

    def process_single_frame(self, romp_results: dict):
        ids = romp_results["id"]
        vertices_list = romp_results["vertices"]
        positions = romp_results["positions"]
        global_orients = romp_results["global_orient"]
        joints_3d = romp_results["joints_3d"]
        ids_to_delete = [str(id) for id in romp_results["deleted_ids"]]
        assert len(ids) == len(vertices_list) == len(positions)
        logging.info([len(ids), len(vertices_list), len(positions)])
        for id, vertices, position, global_orient, joint_3d in zip(
            ids, vertices_list, positions, global_orients, joints_3d
        ):

            if not (np.isnan(vertices).any() or np.isinf(vertices).any()):
                if id not in self.human_meshes:
                    self.add_mesh(id, vertices, position, global_orient, joint_3d)
                else:
                    self.update_mesh(id, vertices, position, global_orient, joint_3d)
                if not (np.isnan(position).any() or np.isinf(position).any()):
                    self.set_position(id, *position)
                    self.text_box_adjust(id, global_orient, joint_3d)

            # self.panda_app.camera.lookAt(self.human_meshes[id].render_node)

        for id in self.human_meshes:
            if id in ids:
                self.human_meshes[id].render_node.show()
                self.text_box[id].get_node().show()
            else:
                self.human_meshes[id].render_node.hide()
                self.text_box[id].get_node().hide()

        for id in ids_to_delete:
            self.remove_mesh(id)
            self.remove_text_box(id)

        self.processed_frame_count += 1

    def get_3d_camera_frame(self):
        self.panda_app.graphicsEngine.renderFrame()
        dr = base.camNode.getDisplayRegion(0)
        tex = dr.getScreenshot()
        data = tex.getRamImage()
        v = memoryview(data).tolist()
        img = np.array(v, dtype=np.uint8)
        img = img.reshape((tex.getYSize(), tex.getXSize(), 4))
        img = img[::-1]
        return img

    def set_pre_loaded_cam_movement(self):
        self.panda_app.camera.setPos(
            self.cam_positions_loaded[self.processed_frame_count]
        )
        self.panda_app.camera.setHpr(self.cam_angles_loaded[self.processed_frame_count])

    def save_cam_movement(self):
        self.cam_positions.append(self.panda_app.camera.getPos())
        self.cam_angles.append(self.panda_app.camera.getHpr())


def pass_statement():
    pass


if __name__ == "__main__":
    from direct.directbase import DirectStart
    from human_3d.zed2 import RompConnector, run_mode

    base = DirectStart.base
    # base.oobeCull(cam=base.cam)
    # base.oobeCull()
    once = True
    zed_romp_con = None
    romp_render = None

    def render_task(task):
        global once
        global zed_romp_con
        global romp_render
        global cam_axis
        # global floor_axis
        # grid = utils.ThreeAxisGrid(50, 0, 50)

        if once:
            # big room
            room = utils.get_room(
                floor_size_x=6,
                floor_size_z=8,
                ceiling_height=3,
                lr_wallpos=3,
                fb_wallpos=4,
                lr_wall_length=4,
                fb_wall_length=3,
            )
            # small room
            # room = utils.get_room(
            #     floor_size_x=3.4,
            #     floor_size_z=4,
            #     ceiling_height=3,
            #     lr_wallpos=1.7,
            #     fb_wallpos=2,
            #     lr_wall_length=2,
            #     fb_wall_length=1.7,
            # )

            romp_render = ROMPPandaRenderer(
                panda_app=base,
                project_root=".",
                default_texture_path="human_3d/ROMP/models/smpl/texture_dot_jeans.jpg",
            )

            zed_romp_con = RompConnector(
                config_path="human_3d/ROMP/src/configs/video.yml",
                romp_visualizer=False,
                run_mode=run_mode.LIVE,
                svo_path="svo_data/ZED/HD720_SN23261742_15-49-33.svo",
                romp_data_path="svo_data/romp_data_HD720_SN23261742_15-49-33_all_joints.pkl",
                saved_frames_path="svo_data/frames_HD720_SN23261742_15-49-33.pkl",
            )
            # zed_romp_con.load_frame_data(
            #     data_path="svo_data/romp_data_HD720_SN23261742_15-49-33_all_joints.pkl",
            #     frames_path="svo_data/frames_HD720_SN23261742_15-49-33.pkl",
            #     apply_filter=True,
            # )

            axis = utils.P3DCreateAxes(1, 0)
            axis.reparentTo(base.render)
            camera_info = zed_romp_con.zed_cam.get_zed_params_left()
            romp_render.set_cam_parameters(camera_info)
            cam_axis = utils.P3DCreateAxes(1, 0)
            cam_axis.reparentTo(romp_render.zed_axis)
            romp_render.panda_app.camera.reparentTo(romp_render.zed_cam_node)

            # floor_axis = grid.create()
            # floor_axis.reparentTo(romp_render.panda_app.render)
            # floor_axis.setPos(0, 1, 0)

            room.setHpr(-40, 0, -4)
            room.setP(room, -8)
            room.setPos(0, -1.5, 1)
            room.reparentTo(romp_render.panda_app.render)

            # Room light
            # d_light_0 = panda3d.core.DirectionalLight('pointLight')
            # d_light_0.setColor((1, 1, 1, 1))
            # # point_light.attenuation = (1, 0, 1)
            # dLightNP_0 = romp_render.panda_app.render.attachNewNode(d_light_0)
            # dLightNP_0.setPos(room, 1, 3.5, 1.7)
            # dLightNP_0.lookAt(room)
            # romp_render.panda_app.render.setLight(dLightNP_0)

            point_light_0 = panda3d.core.PointLight("pointLight")
            point_light_0.setColor((1, 1, 1, 1))
            # point_light.attenuation = (1, 0, 1)
            point_light_np_0 = romp_render.panda_app.render.attachNewNode(point_light_0)
            point_light_np_0.setPos(room, 1, 3.5, 1.7)
            romp_render.panda_app.render.setLight(point_light_np_0)

            # point_light = panda3d.core.PointLight('pointLight')
            # point_light.setColor((1, 1, 1, 1))
            # # point_light.attenuation = (1, 0, 1)
            # pointLightNP = romp_render.panda_app.render.attachNewNode(point_light)
            # pointLightNP.setPos(room, 1, -3.5, 1.7)
            # romp_render.panda_app.render.setLight(pointLightNP)

            ambient_light = panda3d.core.AmbientLight("ambientLight")
            ambient_light.setColor((1, 1, 1, 1))
            ambient_light_np = romp_render.panda_app.render.attachNewNode(ambient_light)
            romp_render.panda_app.render.setLight(ambient_light_np)

            romp_render.panda_app.camera.setY(romp_render.panda_app.camera, 1)
            # romp_render.zed_cam_node.setY(romp_render.zed_cam_node, -1)
            romp_render.panda_app.render.setAntialias(
                panda3d.core.AntialiasAttrib.MMultisample
            )

            # romp_render.panda_app.plnp.reparentTo(room)

            pos, quat = zed_romp_con.zed_cam.get_cam_pose()
            romp_render.set_zed_cam_node_pose(pos, quat)

            once = False

        ret, romp_out = zed_romp_con.run(
            frame_skip=0,
            save_frames=True,
            save_frame_path="frames_walk_3.pkl",
            save_romp_data=True,
            save_romp_path="romp_walk_3.pkl",
        )
        # ret, romp_out = zed_romp_con.run_from_file()

        if romp_out is not None:
            if romp_out["vertices"].ndim >= 2:
                romp_render.process_single_frame(romp_out)
                romp_render.zed_cam_node.setP(180)

                # pos, quat = zed_romp_con.zed_cam.get_cam_pose()
                # romp_render.set_zed_cam_node_pose(pos, quat)

                # print(romp_render.panda_app.camera.getPos())

                if romp_render.cam_positions_loaded is not None:
                    romp_render.set_pre_loaded_cam_movement()
                else:
                    romp_render.save_cam_movement()

                # graph_im = draw_scene_graph(romp_render.panda_app.render)
                # cv2.imshow("node graph", cv2.resize(graph_im, (950, 950)))
                # cv2.waitKey(1)

                rendered_img = romp_render.get_3d_camera_frame()
                cv2.imshow("img", rendered_img)
                cv2.waitKey(1)

                # print(romp_render.zed_cam_node.getHpr())
                # pos = (5,5,5)
                # romp_render.set_cam_pose(pos, quat)
                # print(pos)
        if not ret:
            if romp_render.cam_positions_loaded is None:
                print("writing cam position data")
                with open("svo_data/cam_positions.pkl", "wb") as file:
                    pickle.dump(romp_render.cam_positions, file)
                with open("svo_data/cam_angles.pkl", "wb") as file:
                    pickle.dump(romp_render.cam_angles, file)
                print("done")
            return task.done
        else:
            return task.again

    # base.taskMgr.setupTaskChain("romp", numThreads=1)
    base.taskMgr.add(render_task, "romp_render", taskChain="romp")
    base.run()
