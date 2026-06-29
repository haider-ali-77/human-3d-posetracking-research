import pydot
import cv2
import numpy as np
import panda3d.core as p3d


def get_label(node: p3d.NodePath):
    x, y, z = node.getPos()
    h, p, r = node.getHpr()
    label_dict = {"x": x, "y": y, "z": z, "h": h, "p": p, "r": r}
    label = ""
    for key, value in label_dict.items():
        if value == 0:
            continue
        label += "{}={:.2f}\n".format(key, value)
    return label


def draw_scene_graph(rootnode: p3d.NodePath, graph: pydot.Dot = None, node_idx=0):
    if graph is None:
        graph = pydot.Dot("my_graph", graph_type="graph", bgcolor="white")
    label = rootnode.name
    info_label = get_label(rootnode)
    if info_label != "":
        label += "\n" + info_label

    graph.add_node(pydot.Node(rootnode.__str__(), shape="circle", label=label))
    if len(rootnode.ancestors) > 1:
        graph.add_edge(
            pydot.Edge(
                rootnode.ancestors[1].__str__(), rootnode.__str__(), color="blue"
            )
        )

    for childnode in rootnode.children:
        draw_scene_graph(childnode, graph, node_idx + 1)
    if node_idx == 0:
        im_buf = graph.create_png()
        im_arr = np.frombuffer(im_buf, "uint8")
        im_cv = cv2.imdecode(im_arr, cv2.IMREAD_ANYCOLOR)
        return im_cv
