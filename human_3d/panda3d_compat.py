import pickle
import os
import logging
import panda3d.core
import numpy as np
from direct.showbase.ShowBase import ShowBase
from OutdoorEnv import pymesh
from OutdoorEnv import utils
import math

panda3d.core.loadPrcFileData("", "coordinate-system yup-right")


class ROMPPandaRenderer:
    def __init__(
        self,
        panda_app: ShowBase,
        project_root=".",
        smpl_neutral_path="human_3d/ROMP/models/smpl/SMPL_NEUTRAL.pkl",
        uv_path="human_3d/ROMP/models/smpl/uv_table.npy",
        default_texture_path="human_3d/ROMP/models/smpl/SMPL_sampleTex_m.jpg",
    ):
        self.node_name_prefix = "human_romp"
        self.zed_axis = panda_app.render.attach_new_node("zed_cam_root_node")
        self.zed_cam_node = panda_app.render.attach_new_node("zed_cam_dummy_node")
        self.zed_lens = panda3d.core.MatrixLens()

        self.models_node = self.zed_cam_node.attachNewNode(self.node_name_prefix)
        # self.models_node.setP(180)
        # self.models_node = panda_app.cam.attachNewNode(self.node_name_prefix)
        self.human_meshes = {}  # id:mesh
        self.faces = self.get_romp_faces(os.path.join(project_root, smpl_neutral_path))
        self.uv = self.get_romp_uv(os.path.join(project_root, uv_path))

        self.default_texture = panda_app.loader.loadTexture(
            os.path.join(project_root, default_texture_path)
        )
        if self.default_texture is None:
            logging.info("Couldn't Load Default Texture")
        self.panda_app = panda_app
        base.cam.setPos(5, 5, 5)
        base.cam.lookAt(base.camera)
        self.updated_cam_lookat = False
        self.call_add_mesh_once = True
        # self.fix_zed_axis()
        # base.camLens.setNear(0.1)
        # panda_app.cam.lookAt(0,0,0)
        self.fix_zed_axis_node(self.models_node)

    def set_cam_parameters(self, info):
        # None
        # self.panda_app.camLens.setNearFar(2/1000, 100)
        # self.panda_app.camLens.setFov(info.h_fov, info.v_fov)
        # print(info.h_fov, info.v_fov)
        # self.panda_app.camLens.setFocalLength(2.12)
        # self.panda_app.camLens.setAspectRatio(info.image_size.width / info.image_size.height)

        # ###############################
        projection = panda3d.core.LMatrix4()
        zfar = 100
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

    def update_mesh(self, id, vertices):
        self.human_meshes[id].update_model(vertices=vertices)

    def set_position(self, id, x, y, z):
        # cam_hpr = self.panda_app.cam.getHpr()
        self.human_meshes[id].render_node.setPos(x, -(y - 0.5), z + 0.5)

    def add_mesh(self, id: str, vertices):
        node_name = self.node_name_prefix + "_" + str(id)
        self.human_meshes[id] = pymesh.OnlineMeshPanda(
            faces=self.faces, initial_vertices=vertices, node_name=node_name, uv=self.uv
        )
        node_path = self.models_node.attachNewNode(self.human_meshes[id].node)
        node_path.setTexture(self.default_texture)
        self.human_meshes[id].render_node = node_path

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
        # self.set_node_pose(self.zed_cam_node, position, quaternion)

    def set_node_pose(self, node, position, quaternion):
        node.setPos(*position)
        plquat = panda3d.core.LQuaternion(*quaternion)
        node.setQuat(plquat)

    def remove_mesh(self, id: str):
        self.human_meshes.pop(id)
        # logging.info(f'id removed: {id}')
        print("id removed")

    def process_single_frame(self, romp_results: dict):
        ids = romp_results["id"]
        vertices_list = romp_results["vertices"]
        positions = romp_results["positions"]
        ids_to_delete = [str(id) for id in romp_results["deleted_ids"]]
        assert len(ids) == len(vertices_list) == len(positions)
        logging.info([len(ids), len(vertices_list), len(positions)])
        for id, vertices, position in zip(ids, vertices_list, positions):
            if id not in self.human_meshes:
                self.add_mesh(id, vertices)
            else:
                self.update_mesh(id, vertices)
            # print(np.isnan(position).any(), np.isinf(position).any())\
            print(position)
            if not (np.isnan(position).any() or np.isinf(position).any()):
                self.set_position(id, *position)
                # self.set_position(id, 0,0,0)

            # self.panda_app.camera.lookAt(self.human_meshes[id].render_node)

        for id in self.human_meshes:
            if id in ids:
                self.human_meshes[id].render_node.show()
            else:
                self.human_meshes[id].render_node.hide()

        for id in ids_to_delete:
            self.remove_mesh(id)


if __name__ == "__main__":
    from direct.directbase import DirectStart
    from human_3d.zed2 import RompConnector

    base = DirectStart.base
    # base.oobeCull(cam=base.cam)
    base.oobeCull()
    once = True
    zed_romp_con = None
    romp_render = None

    def render_task(task):
        global once
        global zed_romp_con
        global romp_render
        global cam_axis
        global floor_axis
        grid = utils.ThreeAxisGrid(50, 0, 50)
        if once:

            zed_romp_con = RompConnector(
                config_path="human_3d/ROMP/src/configs/video.yml",
                romp_visualizer=False,
            )
            romp_render = ROMPPandaRenderer(panda_app=base, project_root=".")
            axis = utils.P3DCreateAxes(2, 50)
            axis.reparentTo(base.render)
            camera_info = zed_romp_con.zed_cam.get_zed_params_left()
            romp_render.set_cam_parameters(camera_info)

            cam_axis = utils.P3DCreateAxes(10, 10)
            # cam_axis.reparentTo(base.render)
            cam_axis.reparentTo(romp_render.zed_axis)
            base.camera.reparentTo(romp_render.zed_cam_node)

            floor_axis = grid.create()
            floor_axis.reparentTo(romp_render.zed_cam_node)
            # cam_axis.setPos(romp_render.zed_axis.getPos())
            # cam_axis.setHpr(romp_render.zed_axis.getHpr())

            world_pos, world_quat = zed_romp_con.zed_cam.get_cam_pose()

            once = False

        ret, romp_out = zed_romp_con.run(4, save_frames=False, romp_renderer=False)
        if romp_out is not None:
            if romp_out["vertices"].ndim >= 2:
                romp_render.process_single_frame(romp_out)
                pos, quat = zed_romp_con.zed_cam.get_cam_pose()
                romp_render.set_zed_cam_node_pose(pos, quat)

                # print(romp_render.zed_cam_node.getHpr())
                # pos = (5,5,5)
                # romp_render.set_cam_pose(pos, quat)
                # print(pos)
        return task.again

    base.taskMgr.add(render_task, "romp_render")
    base.run()
