import numpy as np
from direct.showbase.ShowBase import ShowBase
import panda3d.core
import pickle

from panda3d.core import loadPrcFileData

loadPrcFileData("", "coordinate-system yup-right")


# %%
class OnlineMeshPanda:
    def __init__(
        self,
        faces,
        initial_vertices: np.ndarray = None,
        num_vertices: int = None,
        node_name: str = "gnode",
        uv: np.ndarray = None,
    ):
        """
        This class creates mesh from vertices and faces. Faces here are assumed to be triangular.
        Class also supports mesh animation through vertex updates.

        :param faces: numpy array of Nx3 faces with each row containing vertex indices representing
            three corners of a triangular face.
        :param initial_vertices: The vertices with which our model will be created. Give this
            argument to create a panda3d model with node in self.node object. If initial vertices
            are not given then you must call the create model method once to create the model.
        :param num_vertices: If initial vertices are not given it is recommended that you provide
            this argument so that panda3d can initialize vertex data. Otherwise model creation will
            be extremely slow.
        :param node_name: Specify the name of the node where you want your model to reside. You
            should give different name to each model created.
        """
        if uv is None:
            format = panda3d.core.GeomVertexFormat().get_v3()  # only vertices
        else:
            format = panda3d.core.GeomVertexFormat().get_v3t2()  # with uv map

        vdata = self.vdata = panda3d.core.GeomVertexData(
            "name", format, panda3d.core.Geom.UHDynamic
        )
        if num_vertices is not None:
            vdata.setNumRows(num_vertices)
        elif initial_vertices is not None:
            vdata.setNumRows(initial_vertices.shape[0])
        self.faces = faces
        self.initial_vertices = initial_vertices
        self.uv = uv
        if self.initial_vertices is not None:
            self.create_model(self.initial_vertices, node_name=node_name)
        self.render_node = None

    def create_model(
        self, vertices: np.ndarray = None, node_name="gnode"
    ) -> panda3d.core.GeomNode:
        """
        Initializes the model optimized for dynamic vertices and constant faces
        :param vertices: Nx3 array of vertices
        :param node_na      me: Panda3d node name for the model
        :return: A panda3d geometry node to be attached in render graph
        """
        if vertices is None:
            vertices = self.initial_vertices
        vertex = panda3d.core.GeomVertexWriter(self.vdata, "vertex")
        uv_writer = panda3d.core.GeomVertexWriter(self.vdata, "texcoord")
        for vert in vertices:
            vertex.addData3(*vert)
        if self.uv is not None:
            for u, v in self.uv:
                uv_writer.addData2(u, v)
        prim = panda3d.core.GeomTriangles(panda3d.core.Geom.UHStatic)
        for face in self.faces:
            prim.addVertices(*face)

        geom = panda3d.core.Geom(self.vdata)
        geom.addPrimitive(prim)
        node = panda3d.core.GeomNode(node_name)
        node.addGeom(geom)
        self.node = node

        return node

    def update_model(self, vertices: np.ndarray):
        """
        Update the vertices of geom model created

        :param vertices:
        :return:
        """
        vertex = panda3d.core.GeomVertexWriter(self.vdata, "vertex")
        for vert in vertices:
            vertex.setData3(*vert)

    def fetch_vertices(self):
        return self.initial_vertices


# %%
class showcaseApp(ShowBase):
    def __init__(self):
        ShowBase.__init__(self)
        test_vid_results = np.load(
            "../models/human/pymeshes/test_vid_8_output.npz", allow_pickle=True
        )
        # uv = utils.get_model_uv('../models/human/pymeshes/smpl_uv.obj')
        uv = np.load("../human_3d/ROMP/models/smpl/uv_table.npy")
        tex = self.loader.load_texture(
            "../human_3d/ROMP/models/smpl/SMPL_sampleTex_f.jpg"
        )
        tex = self.loader.load_texture("../models/human/pymeshes/index.png")

        self.test_vid_results = test_vid_results
        keys = [
            "cam",
            "global_orient",
            "body_pose",
            "betas",
            "id",
            "verts",
            "verts_camed",
        ]
        print(keys)
        with open("../models/human/pymeshes/SMPL_NEUTRAL.pkl", "rb") as pfile:
            smpl_neutral = pickle.load(pfile, encoding="latin1")
            faces = smpl_neutral["f"]

        initial_verts = test_vid_results["results"][0]["verts"][0]

        self.id = test_vid_results["results"][0]["id"][0]
        self.verts_list = []
        self.ids_list = []
        self.smpl_body_model = OnlineMeshPanda(
            faces=faces, initial_vertices=initial_verts, uv=uv
        )
        nodePath = self.render.attach_new_node(self.smpl_body_model.node)
        nodePath.setPos(0, 0, 0)
        nodePath.setTexture(tex)
        for result in self.test_vid_results["results"]:
            self.verts_list.append(result["verts"])
            self.ids_list.append(result["id"])

        self.cam.setPos(4, 4, 4)
        self.cam.lookAt(nodePath)
        self.frame_cnt = 1
        # plight = panda3d.core.DirectionalLight("plight")
        # # plight.setColor((0.2, 0.2, 0.2, 1))
        # plnp = self.cam.attachNewNode(plight)
        # plnp.setPos(0, 0, 0)
        # self.render.setLight(plnp)
        self.taskMgr.doMethodLater(1 / 22, self.updateVert, "updateVerts")

    def updateVert(self, task):
        # print(self.frame_cnt)
        ids = self.ids_list[self.frame_cnt]
        idx = np.argwhere(np.array(ids) == self.id)[0, 0]
        verts = self.verts_list[self.frame_cnt][idx]
        self.smpl_body_model.update_model(vertices=verts)
        self.frame_cnt += 1
        return task.again


if __name__ == "__main__":
    app = showcaseApp()
    app.run()
