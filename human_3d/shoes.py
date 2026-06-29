# import panda3d.core as p3d
# import time

# import panda3d.core
import trimesh

# import pyrender

import panda3d

# from panda3d.core import *
# from direct.showbase.ShowBase import ShowBase
from envcore import pymesh

# from direct.directbase import DirectStart


from direct.showbase.ShowBase import ShowBase
from direct.task import Task

# import time

# from panda3d.core import

from panda3d.core import loadPrcFileData
import numpy as np
import pickle
from sklearn import linear_model

# from envcore.utils import system_config
from envcore.utils import user_config

loadPrcFileData("", "load-file-type p3assimp")
loadPrcFileData("", "coordinate-system yup-right")

config = {
    "shoe1": {
        "right": {
            "model-path": "models/shoes/shoe1/shoe_right.obj",
            "texture-path": "models/shoes/shoe1/converse.jpg",
            "coordinates": {
                "big-toe": [-0.0763, -1.1473, 0.1887],
                "small-toe": [-0.1428, -1.1480, 0.1637],
                "left-ankle": [-0.0759, -1.0603, -0.0411],
                "right-ankle": [-0.1471, -1.0603, -0.0419],
                "heel": [-0.1111, -1.1716, -0.0840],
            },
        },
        "left": {
            "model-path": "models/shoes/shoe1/shoe_left.obj",
            "texture-path": "models/shoes/shoe1/converse.jpg",
            "coordinates": {
                "big-toe": [0.0763, -1.1473, 0.1887],
                "small-toe": [0.1428, -1.1480, 0.1637],
                "left-ankle": [0.1471, -1.0603, -0.0419],
                "right-ankle": [0.0759, -1.0603, -0.0411],
                "heel": [0.1111, -1.1716, -0.0840],
            },
        },
    },
    "shoe2": {
        "right": {
            "model-path": "models/shoes/shoe2/shoe_right.obj",
            "texture-path": "models/shoes/shoe2/Boots_Diffuse1.tga",
            "coordinates": {
                "big-toe": [-0.0763, -1.1473, 0.1887],
                "small-toe": [-0.1428, -1.1480, 0.1637],
                "left-ankle": [-0.0559, -1.0603, -0.0311],
                "right-ankle": [-0.1371, -1.0603, -0.0319],
                "heel": [-0.1111, -1.1716, -0.0640],
            },
        },
        "left": {
            "model-path": "models/shoes/shoe2/shoe_left.obj",
            "texture-path": "models/shoes/shoe2/Boots_Diffuse1.tga",
            "coordinates": {
                "big-toe": [0.0763, -1.1473, 0.1887],
                "small-toe": [0.1428, -1.1480, 0.1637],
                "left-ankle": [0.1371, -1.0603, -0.0319],
                "right-ankle": [0.0559, -1.0603, -0.0311],
                "heel": [0.1111, -1.1716, -0.0640],
            },
        },
    },
    "shoe3": {
        "right": {
            "model-path": "models/shoes/shoe3/shoe_right.obj",
            "texture-path": "models/shoes/shoe3/vans_01.jpg",
            "coordinates": {
                "big-toe": [-0.0763, -1.1473, 0.1887],
                "small-toe": [-0.1428, -1.1480, 0.1637],
                "left-ankle": [-0.0759, -1.0603, -0.0311],
                "right-ankle": [-0.1371, -1.0603, -0.0319],
                "heel": [-0.1111, -1.1716, -0.0640],
            },
        },
        "left": {
            "model-path": "models/shoes/shoe3/shoe_left.obj",
            "texture-path": "models/shoes/shoe3/vans_01.jpg",
            "coordinates": {
                "big-toe": [0.0763, -1.1473, 0.1887],
                "small-toe": [0.1428, -1.1480, 0.1637],
                "left-ankle": [0.1371, -1.0603, -0.0319],
                "right-ankle": [0.0759, -1.0603, -0.0311],
                "heel": [0.1111, -1.1716, -0.0640],
            },
        },
    },
    "shoe4": {
        "right": {
            "model-path": "models/shoes/shoe4/shoe_right.obj",
            "texture-path": "models/shoes/shoe4/PB170_Sneaker_Low_diffuse.jpg",
            "coordinates": {
                "big-toe": [-0.0763, -1.1473, 0.1887],
                "small-toe": [-0.1428, -1.1480, 0.1637],
                "left-ankle": [-0.0759, -1.0803, -0.0311],
                "right-ankle": [-0.1171, -1.0803, -0.0319],
                "heel": [-0.1111, -1.1616, -0.0640],
            },
        },
        "left": {
            "model-path": "models/shoes/shoe4/shoe_left.obj",
            "texture-path": "models/shoes/shoe4/PB170_Sneaker_Low_diffuse.jpg",
            "coordinates": {
                "big-toe": [0.0763, -1.1473, 0.1887],
                "small-toe": [0.1428, -1.1480, 0.1637],
                "left-ankle": [0.1171, -1.0803, -0.0319],
                "right-ankle": [0.0759, -1.0803, -0.0311],
                "heel": [0.1111, -1.1616, -0.0640],
            },
        },
    },
    "human_model": {
        "sd": {
            "right": {
                "vertex-indices": {
                    "big-toe": 6617,
                    "small-toe": 6714,
                    "left-ankle": 6599,
                    "right-ankle": 6605,
                    "heel": 6825,
                },
            },
            "left": {
                "vertex-indices": {
                    "big-toe": 3217,
                    "small-toe": 3314,
                    "left-ankle": 3206,
                    "right-ankle": 3198,
                    "heel": 3426,
                },
            },
        },
        "hd": {
            "right": {
                "vertex-indices": {
                    "big-toe": 8465,
                    "small-toe": 8474,
                    "left-ankle": 8447,
                    "right-ankle": 8455,
                    "heel": 8673,
                },
            },
            "left": {
                "vertex-indices": {
                    "big-toe": 5771,
                    "small-toe": 5780,
                    "left-ankle": 5761,
                    "right-ankle": 5753,
                    "heel": 8885,
                },
            },
        },
    },
}

# Y up Z forward (xyz coordinated)
coordinates_right = {
    "big-toe": [-0.0608, -1.1512, 0.2149],
    "small-toe": [-0.1384, -1.1414, 0.1877],
    "left-ankle": [-0.0604, -1.0570, -0.0342],
    "right-ankle": [-0.1435, -1.0570, -0.0350],
    "heel": [-0.1015, -1.1776, -0.0806],
}

coordinates_left = {
    "big-toe": [0.0608, -1.1512, 0.2149],
    "small-toe": [0.1384, -1.1414, 0.1877],
    "left-ankle": [0.0604, -1.0570, -0.0342],
    "right-ankle": [0.1435, -1.0570, -0.0350],
    "heel": [0.1015, -1.1776, -0.0806],
}


def smpl_obj_exchange(neutral_file_path):
    with open(neutral_file_path, "rb") as file:
        smpl_neutral = pickle.load(file, encoding="latin1")
    # sm = trimesh.creation.uv_sphere(radius=1, )
    mesh = trimesh.Trimesh(smpl_neutral["v_template"], smpl_neutral["f"])
    mesh.export("smpl_neutral.obj")

    obj_file = trimesh.exchange.obj.export_obj(mesh)
    return obj_file


# def show_rendering(self):
# m = pyrender.Mesh.from_trimesh(self.sm)
#
# scene = pyrender.scene.Scene.from_trimesh_scene(self.model)
# scene.add(m)
# pyrender.viewer.Viewer(scene, use_raymond_lighting=True)


# class Shoe:
#     def __init__(self,self.shoe='shoe1',foot='right'):
#         self.vertex_indices = config[self.shoe][foot]['vertex-indices']
#         model = self.model = trimesh.load(config[self.shoe][foot]['model-path'])
#         self.sm = trimesh.creation.uv_sphere(radius=1,)

# def show_rendering(self):
#
#     m = pyrender.Mesh.from_trimesh(self.sm)
#
#     scene = pyrender.scene.Scene.from_trimesh_scene(self.model)
#     scene.add(m)
#     pyrender.viewer.Viewer(scene,use_raymond_lighting=True)


class Shoe:
    def __init__(self, shoe="shoe2", foot="right"):
        self.foot = foot
        self.shoe = shoe
        # self.vertex_indices = config[shoe][foot]["vertex-indices"]
        model = self.model = trimesh.load(config[shoe][foot]["model-path"])
        # process=False, maintain_order=True)
        #
        self.model_mesh = pymesh.OnlineMeshPanda(
            faces=np.array(model.faces),
            initial_vertices=np.array(model.vertices),
            uv=np.array(model.visual.uv),
        )
        self.texture = panda3d.core.Texture()
        self.texture.read(config[shoe][foot]["texture-path"])
        # self.texture = panda3d.core.Texture(config[shoe][foot]['texture-path'])

    def update_shoe_mesh(self, transformed_verts):
        self.model_mesh.update_model(transformed_verts)

    def get_shoe_verts(self):
        return np.array(self.model.vertices)

    def get_shoe_node(self):
        return self.model_mesh

    def estimate_transform(self, human_verts):
        point_list = (
            config.get("human_model")
            .get("hd")
            .get(self.foot)
            .get("vertex-indices")
            .keys()
        )
        human_points = []
        shoe_points = []
        for point_name in point_list:
            # shoe_ind = config["shoe1"][shoe]["vertex-indices"][point_name]
            human_ind = config["human_model"]["hd"][self.foot]["vertex-indices"][
                point_name
            ]
            human_points.append(human_verts[human_ind])
            # shoe_points.append(shoe_verts[shoe_ind])
            shoe_points.append(config[self.shoe][self.foot]["coordinates"][point_name])
        human_points = np.stack(human_points)
        shoe_points = np.stack(shoe_points)

        self.estimator = linear_model.RANSACRegressor()
        # self.estimator = linear_model.LinearRegression()
        self.estimator.fit(shoe_points, human_points)

    def vertex_transform(self, vertex):
        transformed_vert = self.estimator.predict(np.array(np.expand_dims(vertex)))
        return transformed_vert

    def transformed_shoe_vertices(self):
        return self.estimator.predict(self.get_shoe_verts())

    def shoe_transform_node(self, human_verts, transform=True):
        if transform:
            self.estimate_transform(human_verts)
            transformed_verts = self.transformed_shoe_vertices()
            self.update_shoe_mesh(transformed_verts)
        return self.get_shoe_node()

    def get_human_verts(
        self,
        # neutral_file_path="human_3d/ROMP/models/smpl/SMPL_NEUTRAL.pkl",
        neutral_file_path="human_3d/expose/data/models/smplx/SMPLX_NEUTRAL.pkl",
    ):
        with open(neutral_file_path, "rb") as file:
            smpl_neutral = pickle.load(file, encoding="latin1")
        return smpl_neutral["v_template"]

    def get_human_faces(
        self,
        # neutral_file_path="human_3d/ROMP/models/smpl/SMPL_NEUTRAL.pkl",
        neutral_file_path="human_3d/expose/data/models/smplx/SMPLX_NEUTRAL.pkl",
    ):
        with open(neutral_file_path, "rb") as file:
            smpl_neutral = pickle.load(file, encoding="latin1")
        return smpl_neutral["f"]


def human_mesh(human_faces, human_verts):
    model_mesh = pymesh.OnlineMeshPanda(
        faces=np.array(human_faces),
        initial_vertices=np.array(human_verts),
        # uv=np.array(model.visual.uv),
    )
    return model_mesh


class MyApp(ShowBase):
    def __init__(self):

        ShowBase.__init__(self)

        self.cube0 = self.loader.loadModel("/home/ahmed/Downloads/sphere.egg")
        self.cube1 = self.loader.loadModel("/home/ahmed/Downloads/sphere.egg")
        self.cube2 = self.loader.loadModel("/home/ahmed/Downloads/sphere.egg")
        self.cube3 = self.loader.loadModel("/home/ahmed/Downloads/sphere.egg")
        self.cube4 = self.loader.loadModel("/home/ahmed/Downloads/sphere.egg")
        self.cube0.setScale(0.02)
        self.cube1.setScale(0.02)
        self.cube2.setScale(0.02)
        self.cube3.setScale(0.02)
        self.cube4.setScale(0.02)

        shoe_type = user_config.config["Human model"]["shoe_type"]
        # right
        self.right_shoe = Shoe(shoe=shoe_type, foot="right")
        self.right_foot_mesh = self.right_shoe.shoe_transform_node(
            self.right_shoe.get_human_verts(), transform=True
        )
        node_path = self.render.attachNewNode(self.right_foot_mesh.node)
        self.right_foot_mesh.render_node = node_path

        # left
        self.left_shoe = Shoe(shoe=shoe_type, foot="left")
        self.left_foot_mesh = self.left_shoe.shoe_transform_node(
            self.right_shoe.get_human_verts(), transform=True
        )
        node_path = self.render.attachNewNode(self.left_foot_mesh.node)
        self.left_foot_mesh.render_node = node_path

        # human
        self.human_mesh = human_mesh(
            self.right_shoe.get_human_faces(), self.right_shoe.get_human_verts()
        )
        node_path = self.render.attachNewNode(self.human_mesh.node)
        self.human_mesh.render_node = node_path

        self.cube0.reparentTo(self.render)
        self.cube1.reparentTo(self.render)
        self.cube2.reparentTo(self.render)
        self.cube3.reparentTo(self.render)
        self.cube4.reparentTo(self.render)

        self.cam.setPos(0, -1, 5)
        # self.cam.lookAt(0, 0, 0)

        # texture = self.loader.loadTexture("models/shoes/shoe1/converse.jpg")
        # texture = self.loader.loadTexture("models/shoes/shoe2/Boots_Diffuse1.tga")
        self.right_foot_mesh.render_node.setTexture(self.right_shoe.texture)
        self.left_foot_mesh.render_node.setTexture(self.left_shoe.texture)

        self.taskMgr.add(self.taskShoe, "TaskShoe")

    def taskShoe(self, task):

        # self.human_mesh.render_node.hide()
        # self.right_foot_mesh.render_node.hide()
        # self.left_foot_mesh.render_node.hide()

        # self.cube0.setPos(*coordinates_left['big-toe'])
        # self.cube1.setPos(*coordinates_left['small-toe'])
        # self.cube2.setPos(*coordinates_left['left-ankle'])
        # self.cube3.setPos(*coordinates_left['right-ankle'])
        # self.cube4.setPos(*coordinates_left['heel'])

        shoe = "left"

        # self.cube0.setPos(*config["shoe1"][shoe]["coordinates"]["big-toe"])
        # self.cube1.setPos(*config["shoe1"][shoe]["coordinates"]["small-toe"])
        # self.cube2.setPos(*config["shoe1"][shoe]["coordinates"]["left-ankle"])
        # self.cube3.setPos(*config["shoe1"][shoe]["coordinates"]["right-ankle"])
        # self.cube4.setPos(*config["shoe1"][shoe]["coordinates"]["heel"])

        self.cube0.setPos(
            # *self.right_shoe.model.vertices[6138]
            *self.left_shoe.get_human_verts()[
                config["human_model"]["hd"][shoe]["vertex-indices"]["big-toe"]
            ]
        )
        self.cube1.setPos(
            # *self.right_shoe.model.vertices[2206]
            *self.left_shoe.get_human_verts()[
                config["human_model"]["hd"][shoe]["vertex-indices"]["small-toe"]
            ]
        )
        self.cube2.setPos(
            *self.left_shoe.get_human_verts()[
                config["human_model"]["hd"][shoe]["vertex-indices"]["left-ankle"]
            ]
        )
        self.cube3.setPos(
            *self.left_shoe.get_human_verts()[
                config["human_model"]["hd"][shoe]["vertex-indices"]["right-ankle"]
            ]
        )
        self.cube4.setPos(
            *self.left_shoe.get_human_verts()[
                config["human_model"]["hd"][shoe]["vertex-indices"]["heel"]
            ]
        )

        return Task.done


if __name__ == "__main__":
    # smpl_obj_exchange("human_3d/ROMP/models/smpl/SMPL_NEUTRAL.pkl")

    app = MyApp()
    app.run()
