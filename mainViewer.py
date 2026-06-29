# pragma preload ShowBase
import math

import numpy as np
from direct.showbase.ShowBase import ShowBase
import panda3d.core

from panda3d.core import loadPrcFile
from panda3d.core import loadPrcFileData
import gltf

# import simplepbr
import GUI.gui
import GUI.filehandler
import envcore.utils
import envcore.state_transition
from hardware import zed2
import envcore.pymesh
import cv2
from human_3d.panda_node_graph import draw_scene_graph

# from envcore.utils import system_config
from envcore.utils import user_config

loadPrcFile("config/Config.prc")
loadPrcFileData("", "win-size 853 480")


class pandaApp(ShowBase):
    def __init__(self):
        ShowBase.__init__(self)
        # self.pipeline = simplepbr.init()
        gltf.patch_loader(self.loader)
        # Vars
        self.modelsOrientationY = 1
        self.modelsOrientationZup = 0
        # envcore.utils.ThreeAxisGrid(axis_thickness=5,grid_thickness=2).create().reparentTo(self.render)
        # envcore.utils.P3DCreateAxes(7,100).reparentTo(self.render)

        # GUI
        self.startGUI()
        # Graphics
        # self.render.setShaderAuto()
        # Models
        # mydir = os.path.abspath(sys.path[0])

        models_dir = user_config.config["Outdoor"]["model_path"]
        # models_dir = "models/outdoor/faux_city/GM Big City"  # Y1Zup0
        print(models_dir)
        # self.models_node = self.render.attach_new_node("models_node")
        self.zed_cam_conn = self.setup_zed()
        # self.zed_cam_conn = None

        self.models = self.loadModels(models_dir=models_dir)

        # Cam Setup
        self.setLightsGLTF()

        print("Done")
        self.spatial_mapping_started = False
        self.mainFSM = envcore.state_transition.MainFSM("MainFSM")
        self.mainFSM.request("ZEDHuman", self, self.zed_cam_conn)
        self.start_orbital_cam_control()
        # self.camera.setPos(0, 10, 200)

        # self.mainFSM.request("ZEDHuman", self, None)
        # self.camera.lookAt(0, 0, 0)

        # self.taskMgr.add(
        #     envcore.utils.panda_task(self.node_graph, type="again"), delay=1
        # )

        self.change_pivot = False
        self.xyz = [0, 0, 0]
        self.hpr = [0, 0, 0]
        self.cameras = {}
        self.calibration_cams = []

    def setup_zed(self):
        if user_config.config["Connector"]["run_mode"] == "LIVE":
            zed_conn = zed2.CamConnector()
        else:
            zed_conn = zed2.CamConnector(
                svo_filepath=user_config.config["Connector"]["svo_file_path"]
            )
            # zed_conn.zed.set_svo_position(300)
        self.taskMgr.setupTaskChain(
            "zed", numThreads=1, threadPriority=panda3d.core.TPLow
        )

        self.taskMgr.add(
            envcore.utils.panda_task(zed_conn.request_frame_update),
            "zed_frame_update",
        )
        # self.taskMgr.add(
        #     envcore.utils.panda_task(zed_conn.request_spatial_map_update,'again'),
        #     'zed_spatial_map_request_update',
        #     delay=10)
        # self.taskMgr.add(
        #     envcore.utils.panda_task(zed_conn.fetch_spatial_map,'again'),
        #     'zed_spatial_map_fetch',
        #     delay=10)
        # self.taskMgr.add(
        #     envcore.utils.panda_task(
        #         lambda: self.continous_spatial_mapping_task(zed_conn), "again"
        #     ),
        #     "zed_spatial_map_fetch",
        #     delay=10,
        # )

        return zed_conn

    # @envcore.utils.panda_task_wrapper('again')
    def continous_spatial_mapping_task(self, zed_conn: zed2.CamConnector):
        zed_conn.request_spatial_map_update()
        ret = zed_conn.fetch_spatial_map()
        if not ret:
            return
        verts = zed_conn.mesh.vertices
        faces = zed_conn.mesh.triangles
        if verts.size > 0 and faces.size > 0:
            faces = faces.astype(np.int)
            pmesh = envcore.pymesh.OnlineMeshPanda(faces=faces, initial_vertices=verts)
            pnode = pmesh.node
            self.models_node.attach_new_node(pnode)

    def start_orbital_cam_control(self):
        self.mainFSM.request("OrbitalCamControl", self)

    def start_zed_cam_control(self):
        self.mainFSM.request("ZedCamControl", self, self.camera, self.zed_cam_conn)

    def start_spatial_mapping(self):
        self.mainFSM.request("DedicatedSpatialMapping")

    def fixModelOrientation(self):
        if self.modelsOrientationZup == 1:
            self.models_node.setP(90)

    def setLightsGLTF(self):
        if not self.models_node.find("**/+Light"):
            distance = 50
            self.light = self.render.attach_new_node(panda3d.core.PointLight("light"))
            self.light.set_pos(0, -distance, distance)
            self.light.node().set_color((3, 3, 3, 1))
            self.render.set_light(self.light)

            # Move lights to render
        self.models_node.clear_light()
        for light in self.models_node.find_all_matches("**/+Light"):
            light.parent.wrt_reparent_to(self.render)
            self.render.set_light(light)
        self.ambient = self.render.attach_new_node(panda3d.core.AmbientLight("ambient"))
        self.ambient.node().set_color((0.2, 0.2, 0.2, 1))
        self.render.set_light(self.ambient)

    def setLights(self):
        sun = panda3d.core.DirectionalLight("sun")
        sun.set_color_temperature(9000)
        sun.color = sun.color * 4
        sun_path = self.render.attach_new_node(sun)
        sun_path.set_pos(100, 100, 0)
        # if self.modelsOrientationY == 1:
        #     sun_path.setP(180)
        sun_path.look_at(self.models[0])
        # sun_path.hprInterval(10.0, (sun_path.get_h(), sun_path.get_p() - 360, sun_path.get_r()),
        #                      bakeInStart=True).loop()
        self.render.set_light(sun_path)
        bmin, bmax = self.models_node.get_tight_bounds(sun_path)
        lens = sun.get_lens()
        lens.set_film_offset((bmin.xz + bmax.xz) * 0.5)
        lens.set_film_size(bmax.xz - bmin.xz)
        lens.set_near_far(bmin.y, bmax.y * 5)
        # Enable shadows; we need to set a frustum for that.
        # sun.get_lens().set_near_far(1, 600)
        # sun.get_lens().set_film_size(20, 40)
        # sun.show_frustum()
        sun.set_shadow_caster(True, 4096, 4096)

        # Also add an ambient light and set sky color.
        # skycol = panda3d.core.VBase3(135 / 255.0, 206 / 255.0, 235 / 255.0)
        skycol = panda3d.core.VBase3(1, 1, 1)

        self.set_background_color(skycol)

        alight = panda3d.core.AmbientLight("sky")
        alight.set_color(panda3d.core.VBase4(0.2, 0.2, 0.2, 1))
        alight_path = self.render.attach_new_node(alight)
        self.render.set_light(alight_path)
        # shader = panda3d.core.Shader.load(
        #     panda3d.core.Shader.SL_GLSL,
        #     "notebooks/sunny/lighting.vert",
        #     "notebooks/sunny/lighting.frag",
        # )
        # self.render.set_shader(shader)

    def loadModels(self, models_dir):

        if user_config.config["Outdoor"]["model_name"] == "faux_city":
            model_util = envcore.utils.Models()
            model_util.direct_load_formats = ["obj"]
            model_util.converter(basedir=models_dir)
            self.models_node = self.render.attachNewNode("models_node")
            models = model_util.loader(
                basedir=models_dir, rootNode=self.models_node, pandaApp=self
            )
            self.models_node.setP(90)

        elif user_config.config["Outdoor"]["model_name"] == "berlin":
            model_util = envcore.utils.Models()
            model_util.direct_load_formats = ["obj"]
            model_util.converter(basedir=models_dir)
            self.models_node = self.render.attachNewNode("models_node")
            models = model_util.loader(
                basedir=models_dir, rootNode=self.models_node, pandaApp=self
            )

            self.models_node.setPos(0, 0, 0)
            # self.models_node.setHpr(-6, 0, 90)
            # self.models_node.setR(self.models_node, 75)

        else:
            models = None
        # self.models_node.setColor(1,1,1,1)
        # self.models_node.setTextureOff(1)
        # myMaterial = panda3d.core.Material()
        # myMaterial.setShininess(25.0)  # Make this material shiny
        # myMaterial.setAmbient((1, 1, 1, 1))  # Make this material blue

        # self.models_node.setMaterial(myMaterial)
        # tex = self.loader.loadTexture('models/textures/empty_roughness.png')
        # models[0].setTexture(0,tex)
        # self.models_node.setDepthOffset(1)
        # self.models_node.setColor(0.5,0.5,0.5,1)
        #
        # self.models_node.flattenLight()
        # self.models_node.setAttrib(panda3d.core.LightRampAttrib.makeHdr2())
        self.taskMgr.add(self.utility_task)

        return models

    def utility_task(self, task):
        # self.dlnp.setHpr(self.dlnp,0,-1,0)
        # print(self.dlnp.getP())
        return task.cont

    def startGUI(self):
        guiApp = GUI.gui.UIApp(self)
        guiApp.run()

    def addFog(self, color=(1, 1, 1), intensity=0.0001):
        myFog = panda3d.core.Fog("Fog Name")
        myFog.setColor(*color)
        myFog.setExpDensity(intensity)
        self.render.setFog(myFog)

    def place_camera(self, cam_dict: dict, refNode=None):
        print("Placing camera")
        # self.cameras[cam_dict['ID']] =
        # if  self.calibration_cams:
        if cam_dict["ID"] not in self.calibration_cams:
            self.calibration_camera = panda3d.core.Camera("calibration_camera")
            self.cameras[cam_dict["ID"]] = self.render.attachNewNode(
                self.calibration_camera
            )
            # zed_lens_info = self.zed_cam_conn.get_zed_params_left()
            # self.set_cam_parameters(
            #     self.calibration_camera, zed_lens_info.v_fov, zed_lens_info.h_fov
            # )
            self.cameras[cam_dict["ID"]].setName(cam_dict["ID"])
            # self.calibration_camera_node.setPos(367, 90, 0)
            # self.change_pivot = True
            self.calibration_cams.append(cam_dict["ID"])

        for key, value in cam_dict.items():
            if key == "X":
                self.cameras[cam_dict["ID"]].setX(value)
            if key == "Y":
                self.cameras[cam_dict["ID"]].setY(value)
            if key == "Z":
                self.cameras[cam_dict["ID"]].setZ(value)
            if key == "H":
                self.cameras[cam_dict["ID"]].setH(value)
            if key == "P":
                self.cameras[cam_dict["ID"]].setP(value)
            if key == "R":
                self.cameras[cam_dict["ID"]].setR(value)

        self.mainFSM.request("CallibrationState", self, self.cameras[cam_dict["ID"]])

        # if refNode is None:
        #     refNode = self.render
        # for key, value in cam_dict.items():
        #     if key == "X":
        #         # self.camera.setX(refNode, value)
        #         self.xyz[0] = value
        #     if key == "Y":
        #         # self.camera.setY(refNode, value)
        #         self.xyz[1] = value
        #     if key == "Z":
        #         # self.camera.setZ(refNode, value)
        #         self.xyz[2] = value
        #     if key == "H":
        #         # self.camera.setH(refNode, value)
        #         self.hpr[0] = value
        #     if key == "P":
        #         # self.camera.setP(refNode, value)
        #         self.hpr[1] = value
        #     if key == "R":
        #         # self.camera.setR(refNode, value)
        #         self.hpr[2] = value
        #     if key == "Fx":
        #         # mat = self.lens.getUserMat()
        #         # mat = panda3d.core.LMatrix4f(mat)
        #         # mat[0][0] = value
        #         # mat[1][1] = value
        #         # print(mat)
        #         # self.lens.setUserMat(mat)
        #         self.set_cam_parameters(self.cam.node(), value, value)

    def set_cam_parameters(self, node, v_fov, h_fov):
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

        fov_y = v_fov * np.pi / 180
        fov_x = h_fov * np.pi / 180
        projection.setCell(0, 0, 1.0 / math.tan(fov_x * 0.5))
        projection.setCell(1, 1, 1.0 / math.tan(fov_y * 0.5))
        projection.setCell(2, 2, -(zfar + znear) / (zfar - znear))
        projection.setCell(2, 3, -1.0)
        projection.setCell(3, 2, -(2.0 * zfar * znear) / (zfar - znear))
        projection.setCell(3, 3, 0)
        # cam_pivot = self.mainFSM.orbital_controller.cam_pivot

        self.zed_lens = panda3d.core.MatrixLens()

        self.zed_lens.setUserMat(projection)

        node.setLens(self.zed_lens)
        pass

    def node_graph(self):
        graph_im = draw_scene_graph(self.render)
        cv2.imshow(
            "node graph",
            cv2.resize(graph_im, [int(s / 2) for s in graph_im.shape[:2]][::-1]),
        )
        cv2.waitKey(1)


app = pandaApp()

app.run()
