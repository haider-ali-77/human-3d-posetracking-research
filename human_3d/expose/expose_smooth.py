import sys
import os
import os.path as osp
from typing import List, Optional
import functools

import resource
import numpy as np
from collections import OrderedDict, defaultdict
from loguru import logger
import cv2

# import argparse
import time
import open3d as o3d
from tqdm import tqdm

# from threadpoolctl import threadpool_limits
import PIL.Image as pil_img
import matplotlib.pyplot as plt

import torch
import torch.utils.data as dutils
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from torchvision.transforms import Compose, ToTensor

from human_3d.expose.expose.data.datasets import ImageFolder, ImageFolderWithBoxes
from human_3d.expose.expose.data.utils import bbox_to_center_scale


from human_3d.expose.expose.data.targets.image_list import to_image_list
from human_3d.expose.expose.utils.checkpointer import Checkpointer

from human_3d.expose.expose.data.build import collate_batch
from human_3d.expose.expose.data.transforms import build_transforms

from human_3d.expose.expose.models.smplx_net import SMPLXNet
from human_3d.expose.expose.config import cfg

# from human_3d.expose.expose.config.cmd_parser import set_face_contour
from human_3d.expose.expose.utils.plot_utils import HDRenderer

os.environ["PYOPENGL_PLATFORM"] = "egl"

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (rlimit[1], rlimit[1]))


Vec3d = o3d.utility.Vector3dVector
Vec3i = o3d.utility.Vector3iVector


class Human3dExpose:
    def __init__(self, image_folder=""):
        exp_cfg = "human_3d/expose/data/conf.yaml"
        expose_batch = 1
        datasets = ["openpose"]
        cfg.merge_from_file(exp_cfg)
        # cfg.merge_from_list(cmd_args.exp_opts)
        cfg.datasets.body.batch_size = expose_batch

        cfg.is_training = False
        cfg.datasets.body.splits.test = datasets

        self.image_folder: str = image_folder
        self.exp_cfg = cfg
        self.show: bool = False
        self.output_folder: str = "OUTPUT_FOLDER"
        self.pause: float = -1
        self.focal_length: float = 5000
        self.rcnn_batch: int = 1
        self.sensor_width: float = 36
        self.save_vis: bool = False
        self.save_params: bool = False
        self.save_mesh: bool = False
        self.degrees: Optional[List[float]] = []
        self.device = None
        self.faces = None
        self.render = False

        self.output_folder_setup()
        self.model = None
        self.device = torch.device("cuda")
        self.model_setup()
        self.hd_imgs = None

    def person_detection(self, frame):

        if not torch.cuda.is_available():
            logger.error("CUDA is not available!")
            sys.exit(3)

        logger.remove()
        logger.add(
            lambda x: tqdm.write(x, end=""),
            level=self.exp_cfg.logger_level.upper(),
            colorize=True,
        )

        expose_dloader = preprocess_images(
            frame,
            self.image_folder,
            self.exp_cfg,
            batch_size=self.rcnn_batch,
            device=self.device,
        )

        return expose_dloader

    def output_folder_setup(self):
        logger.remove()
        demo_output_folder = osp.expanduser(osp.expandvars(self.output_folder))
        logger.info(f"Saving results to: {demo_output_folder}")
        os.makedirs(demo_output_folder, exist_ok=True)

    def model_setup(self):
        # logger.remove()
        self.model = SMPLXNet(self.exp_cfg)
        try:
            self.model = self.model.to(device=self.device)
        except RuntimeError:
            # Re-submit in case of a device error
            sys.exit(3)

        output_folder = self.exp_cfg.output_folder
        checkpoint_folder = osp.join(
            "human_3d/expose", output_folder, self.exp_cfg.checkpoint_folder
        )
        checkpointer = Checkpointer(
            self.model, save_dir=checkpoint_folder, pretrained=self.exp_cfg.pretrained
        )

        arguments = {"iteration": 0, "epoch_number": 0}
        extra_checkpoint_data = checkpointer.load_checkpoint()
        for key in arguments:
            if key in extra_checkpoint_data:
                arguments[key] = extra_checkpoint_data[key]

        self.model.eval()

    def human_estimations(self, expose_dloader):
        total_time = 0
        cnt = 0
        # for bidx, batch in enumerate(tqdm(
        #         expose_dloader, desc='3D model estimation', dynamic_ncols=True)):

        batch = next(iter(expose_dloader))
        full_imgs_list, body_imgs, body_targets = batch
        # if full_imgs_list is None:
        #     continue

        expose_out = self.person_batch_estimate(
            full_imgs_list, body_imgs, body_targets, cnt, total_time
        )

        return expose_out

    def person_batch_estimate(
        self,
        full_imgs_list,
        body_imgs,
        body_targets,
        cnt,
        total_time,
    ):
        # out_params = {}
        full_imgs = to_image_list(full_imgs_list)
        body_imgs = body_imgs.to(device=self.device)
        body_targets = [target.to(self.device) for target in body_targets]
        full_imgs = full_imgs.to(device=self.device)

        torch.cuda.synchronize()
        start = time.perf_counter()

        model_output = self.model(
            body_imgs, body_targets, full_imgs=full_imgs, device=self.device
        )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        cnt += 1
        total_time += elapsed

        hd_imgs = full_imgs.images.detach().cpu().numpy().squeeze()
        body_imgs = body_imgs.detach().cpu().numpy()
        body_output = model_output.get("body")

        _, _, H, W = full_imgs.shape
        #  logger.info(f'{H}, {W}')
        #  H, W, _ = hd_imgs.shape

        model_output["params_out"]["faces"] = self.faces

        if model_output["params_out"]["bbox_cam"].ndim < 2:
            model_output["params_out"]["bbox_cam"] = np.expand_dims(
                model_output["params_out"]["bbox_cam"],
                axis=0,
            )

        camera_scale = model_output["params_out"]["bbox_cam"][:, 0]
        camera_transl = model_output["params_out"]["bbox_cam"][:, 1:]
        body_targets = model_output["params_out"]["targets"]

        hd_params = weak_persp_to_blender(
            body_targets,
            camera_scale=camera_scale,
            camera_transl=camera_transl,
            H=H,
            W=W,
            sensor_width=self.sensor_width,
            focal_length=self.focal_length,
        )
        hd_params = dict(hd_params)

        if self.render:
            (
                stage_n_out,
                model_vertices,
                camera_scale,
                camera_transl,
            ) = self.body_vertices(model_output)
            (
                final_model_vertices,
                camera_scale,
                camera_transl,
            ) = self.final_body_vertices(model_output)
            self.expose_rendering(
                body_output,
                hd_imgs,
                body_imgs,
                model_vertices,
                final_model_vertices,
                self.faces,
                camera_scale,
                camera_transl,
                body_targets,
                W,
                H,
                stage_n_out,
            )

        # hd_params = weak_persp_to_blender(
        #     body_targets,
        #     camera_scale=camera_scale,
        #     camera_transl=camera_transl,
        #     H=H,
        #     W=W,
        #     sensor_width=self.sensor_width,
        #     focal_length=self.focal_length,
        # )
        model_output["params_out"]["hd_params"] = hd_params
        return model_output["params_out"]

    def body_vertices(self, model_output):
        body_output = model_output.get("body", {})
        num_stages = body_output.get("num_stages", 3)
        stage_n_out = body_output.get(f"stage_{num_stages - 1:02d}", {})
        model_vertices = stage_n_out.get("vertices", None)

        if stage_n_out is not None:
            model_vertices = stage_n_out.get("vertices", None)

        self.faces = model_output["faces"]

        if model_vertices is not None:
            model_vertices = model_vertices.detach().cpu().numpy()
            camera_parameters = body_output.get("camera_parameters", {})
            camera_scale = camera_parameters["scale"].detach()
            camera_transl = camera_parameters["translation"].detach()

            return stage_n_out, model_vertices, camera_scale, camera_transl

    def final_body_vertices(self, model_output):
        final_model_vertices = None
        # stage_n_out = model_output.get("body", {}).get("final", {})
        stage_n_out = model_output.get("body", {}).get("stage_02", {})
        if stage_n_out is not None:
            final_model_vertices = stage_n_out.get("vertices", None)

        if final_model_vertices is not None:
            final_model_vertices = final_model_vertices.detach().cpu().numpy()
            camera_parameters = model_output.get("body", {}).get(
                "camera_parameters", {}
            )
            camera_scale = camera_parameters["scale"].detach()
            camera_transl = camera_parameters["translation"].detach()

            return final_model_vertices, camera_scale, camera_transl

    def expose_rendering(
        self,
        body_output,
        hd_imgs,
        body_imgs,
        model_vertices,
        final_model_vertices,
        faces,
        camera_scale,
        camera_transl,
        body_targets,
        W,
        H,
        stage_n_out,
    ):
        self.hd_imgs = hd_imgs
        means = np.array(self.exp_cfg.datasets.body.transforms.mean)
        std = np.array(self.exp_cfg.datasets.body.transforms.std)

        self.render = self.save_vis or self.show
        body_crop_size = (
            self.exp_cfg.get("datasets", {})
            .get("body", {})
            .get("transforms")
            .get("crop_size", 256)
        )
        if self.render:
            hd_renderer = HDRenderer(img_size=body_crop_size)

        if self.render:
            self.hd_imgs = np.transpose(
                undo_img_normalization(self.hd_imgs, means, std), [0, 2, 3, 1]
            )
            self.hd_imgs = np.clip(self.hd_imgs, 0, 1.0)
            # right_hand_crops = body_output.get("right_hand_crops")
            # left_hand_crops = torch.flip(body_output.get("left_hand_crops"), dims=[-1])
            # head_crops = body_output.get("head_crops")
            # # bg_imgs = undo_img_normalization(body_imgs, means, std)

            # right_hand_crops = undo_img_normalization(right_hand_crops, means, std)
            # left_hand_crops = undo_img_normalization(left_hand_crops, means, std)
            # head_crops = undo_img_normalization(head_crops, means, std)

        out_img = OrderedDict()

        hd_params = weak_persp_to_blender(
            body_targets,
            camera_scale=camera_scale,
            camera_transl=camera_transl,
            H=H,
            W=W,
            sensor_width=self.sensor_width,
            focal_length=self.focal_length,
        )

        if self.save_vis:
            bg_hd_imgs = np.transpose(self.hd_imgs, [0, 3, 1, 2])
            out_img["hd_imgs"] = bg_hd_imgs
        if self.render:
            # Render the initial predictions on the original image resolution
            hd_orig_overlays = hd_renderer(
                model_vertices,
                faces,
                focal_length=hd_params["focal_length_in_px"],
                camera_translation=hd_params["transl"],
                camera_center=hd_params["center"],
                bg_imgs=bg_hd_imgs,
                return_with_alpha=True,
            )
            out_img["hd_orig_overlay"] = hd_orig_overlays

        # Render the overlays of the final prediction
        if self.render:
            hd_overlays = hd_renderer(
                final_model_vertices,
                faces,
                focal_length=hd_params["focal_length_in_px"],
                camera_translation=hd_params["transl"],
                camera_center=hd_params["center"],
                bg_imgs=bg_hd_imgs,
                return_with_alpha=True,
                body_color=[0.4, 0.4, 0.7],
            )
            out_img["hd_overlay"] = hd_overlays

        for deg in self.degrees:
            hd_overlays = hd_renderer(
                final_model_vertices,
                faces,
                focal_length=hd_params["focal_length_in_px"],
                camera_translation=hd_params["transl"],
                camera_center=hd_params["center"],
                bg_imgs=bg_hd_imgs,
                return_with_alpha=True,
                render_bg=False,
                body_color=[0.4, 0.4, 0.7],
                deg=deg,
            )
            out_img[f"hd_rendering_{deg:03.0f}"] = hd_overlays

        if self.save_vis:
            for key in out_img.keys():
                out_img[key] = np.clip(
                    np.transpose(out_img[key], [0, 2, 3, 1]) * 255, 0, 255
                ).astype(np.uint8)

        for idx in tqdm(range(len(body_targets)), "Saving ..."):
            fname = body_targets[idx].get_field("fname")
            curr_out_path = osp.join(self.output_folder, fname)
            os.makedirs(curr_out_path, exist_ok=True)

            if self.save_vis:
                for name, curr_img in out_img.items():
                    pil_img.fromarray(curr_img[idx]).save(
                        osp.join(curr_out_path, f"{name}.png")
                    )

            if self.save_mesh:
                # Store the mesh predicted by the body-crop network
                naive_mesh = o3d.geometry.TriangleMesh()
                naive_mesh.vertices = Vec3d(
                    model_vertices[idx] + hd_params["transl"][idx]
                )
                naive_mesh.triangles = Vec3i(faces)
                mesh_fname = osp.join(curr_out_path, f"body_{fname}.ply")
                o3d.io.write_triangle_mesh(mesh_fname, naive_mesh)

                # Store the final mesh
                expose_mesh = o3d.geometry.TriangleMesh()
                expose_mesh.vertices = Vec3d(
                    final_model_vertices[idx] + hd_params["transl"][idx]
                )
                expose_mesh.triangles = Vec3i(faces)
                mesh_fname = osp.join(curr_out_path, f"{fname}.ply")
                o3d.io.write_triangle_mesh(mesh_fname, expose_mesh)

            if self.save_params:
                params_fname = osp.join(curr_out_path, f"{fname}_params.npz")
                out_params = dict(fname=fname)
                for key, val in stage_n_out.items():
                    if torch.is_tensor(val):
                        val = val.detach().cpu().numpy()[idx]
                    out_params[key] = val
                for key, val in hd_params.items():
                    if torch.is_tensor(val):
                        val = val.detach().cpu().numpy()
                    if np.isscalar(val[idx]):
                        out_params[key] = val[idx].item()
                    else:
                        out_params[key] = val[idx]
                np.savez_compressed(params_fname, **out_params)

            if self.show:
                nrows = 1
                ncols = 4 + len(self.degrees)
                fig, axes = plt.subplots(
                    ncols=ncols,
                    nrows=nrows,
                    num=0,
                    gridspec_kw={"wspace": 0, "hspace": 0},
                )
                axes = axes.reshape(nrows, ncols)
                for ax in axes.flatten():
                    ax.clear()
                    ax.set_axis_off()

                axes[0, 0].imshow(self.hd_imgs[idx])
                # axes[0, 1].imshow(out_img['rgb'][idx])
                axes[0, 2].imshow(out_img["hd_orig_overlay"][idx])
                axes[0, 3].imshow(out_img["hd_overlay"][idx])
                start = 4
                for deg in self.degrees:
                    axes[0, start].imshow(out_img[f"hd_rendering_{deg:03.0f}"][idx])
                    start += 1

                plt.draw()
                if self.pause > 0:
                    plt.pause(self.pause)
                else:
                    plt.show()

    def process_frame(self, frame):
        # if frame is not None:
        expose_dloader = self.person_detection(frame)
        print("persons detected --> ", expose_dloader.dataset.__len__())
        if expose_dloader.dataset.__len__() > 0:
            frame_output = self.human_estimations(expose_dloader=expose_dloader)
            if frame_output["verts"].ndim < 3:
                for key in frame_output.keys():
                    if key not in ["faces", "images", "bbox_cam", "hd_params"]:
                        frame_output[key] = np.expand_dims(frame_output[key], axis=0)
        else:
            hd_params_keys = [
                "shift_x",
                "shift_y",
                "transl",
                "focal_length_in_mm",
                "focal_length_in_px",
                "center",
                "sensor_width",
            ]
            frame_output = {
                "id": [],
                "deleted_ids": [],
                "cam": np.array([]),
                "global_orient": np.array([]),
                "body_pose": np.array([]),
                "betas": np.array([]),
                "pj2d": np.array([]),
                "joints_3d": np.array([]),
                "expression": np.array([]),
                "left_hand_pose": np.array([]),
                "right_hand_pose": np.array([]),
                "jaw_pose": np.array([]),
                "verts": np.array([]),
                "faces": np.array([]),
                "disappeared": [],
                "hd_params": dict.fromkeys(hd_params_keys),
            }

        return frame_output


def collate_fn(batch):
    output_dict = dict()

    for d in batch:
        for key, val in d.items():
            if key not in output_dict:
                output_dict[key] = []
            output_dict[key].append(val)
    return output_dict


def preprocess_images(
    frame,
    image_folder: str,
    exp_cfg,
    num_workers: int = 8,
    batch_size: int = 1,
    min_score: float = 0.65,
    scale_factor: float = 1.2,
    device: Optional[torch.device] = None,
    bbox_size_thresh=150,
) -> dutils.DataLoader:

    if device is None:
        device = torch.device("cuda")
        if not torch.cuda.is_available():
            logger.error("CUDA is not available!")
            sys.exit(3)

    rcnn_model = keypointrcnn_resnet50_fpn(pretrained=True)
    rcnn_model.eval()
    rcnn_model = rcnn_model.to(device=device)

    transform = Compose(
        [
            ToTensor(),
        ]
    )

    # Load the images
    dataset = ImageFolder(image_folder, transforms=transform, frame=frame)
    rcnn_dloader = dutils.DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn
    )

    # out_dir = osp.expandvars('$HOME/Dropbox/boxes')
    # os.makedirs(out_dir, exist_ok=True)

    img_paths = []
    bboxes = []
    for bidx, batch in enumerate(tqdm(rcnn_dloader, desc="Processing with R-CNN")):
        batch["images"] = [x.to(device=device) for x in batch["images"]]

        output = rcnn_model(batch["images"])
        for ii, x in enumerate(output):
            img = np.transpose(batch["images"][ii].detach().cpu().numpy(), [1, 2, 0])
            img = (img * 255).astype(np.uint8)

            if frame is None:
                img_path = batch["paths"][ii]
                _, fname = osp.split(img_path)
                fname, _ = osp.splitext(fname)

            #  out_path = osp.join(out_dir, f'{fname}_{ii:03d}.jpg')
            for n, bbox in enumerate(output[ii]["boxes"]):
                bbox = bbox.detach().cpu().numpy()
                if output[ii]["scores"][n].item() < min_score:
                    continue
                if frame is None:
                    img_paths.append(img_path)
                center, scale, bbox_size = bbox_to_center_scale(
                    bbox, dset_scale_factor=1
                )
                if bbox_size > bbox_size_thresh:
                    bboxes.append(bbox)

                #  cv2.rectangle(img, tuple(bbox[:2]), tuple(bbox[2:]),
                #  (255, 0, 0))
            #  cv2.imwrite(out_path, img[:, :, ::-1])

    dataset_cfg = exp_cfg.get("datasets", {})
    body_dsets_cfg = dataset_cfg.get("body", {})

    body_transfs_cfg = body_dsets_cfg.get("transforms", {})
    transforms = build_transforms(body_transfs_cfg, is_train=False)
    # batch_size = body_dsets_cfg.get('batch_size', 64)
    if len(bboxes) == 0:
        batch_size = 1
    else:
        batch_size = len(bboxes)

    expose_dset = ImageFolderWithBoxes(
        img_paths, bboxes, scale_factor=scale_factor, transforms=transforms, frame=frame
    )

    expose_collate = functools.partial(
        collate_batch,
        use_shared_memory=False,  # num_workers > 0,
        return_full_imgs=True,
    )
    expose_dloader = dutils.DataLoader(
        expose_dset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=expose_collate,
        drop_last=False,
        pin_memory=True,
    )
    return expose_dloader


def weak_persp_to_blender(
    targets, camera_scale, camera_transl, H, W, sensor_width=36, focal_length=5000
):
    """Converts weak-perspective camera to a perspective camera"""
    if torch.is_tensor(camera_scale):
        camera_scale = camera_scale.detach().cpu().numpy()
    if torch.is_tensor(camera_transl):
        camera_transl = camera_transl.detach().cpu().numpy()

    output = defaultdict(lambda: [])
    for ii, target in enumerate(targets):
        orig_bbox_size = target.get_field("orig_bbox_size")
        bbox_center = target.get_field("orig_center")
        z = 2 * focal_length / (camera_scale[ii] * orig_bbox_size)

        transl = [camera_transl[ii, 0].item(), camera_transl[ii, 1].item(), z.item()]
        shift_x = -(bbox_center[0] / W - 0.5)
        shift_y = (bbox_center[1] - 0.5 * H) / W
        focal_length_in_mm = focal_length / W * sensor_width
        output["shift_x"].append(shift_x)
        output["shift_y"].append(shift_y)
        output["transl"].append(transl)
        output["focal_length_in_mm"].append(focal_length_in_mm)
        output["focal_length_in_px"].append(focal_length)
        output["center"].append(bbox_center)
        output["sensor_width"].append(sensor_width)
    for key in output:
        output[key] = np.stack(output[key], axis=0)
    return output


def undo_img_normalization(image, mean, std, add_alpha=True):
    if torch.is_tensor(image):
        image = image.detach().cpu().numpy().squeeze()

    out_img = (
        image * std[np.newaxis, :, np.newaxis, np.newaxis]
        + mean[np.newaxis, :, np.newaxis, np.newaxis]
    )
    if add_alpha:
        out_img = np.pad(
            out_img,
            [[0, 0], [0, 1], [0, 0], [0, 0]],
            mode="constant",
            constant_values=1.0,
        )
    return out_img


if __name__ == "__main__":
    expose = Human3dExpose("")
    # frame = cv2.cvtColor(cv2.imread("sample_imgs/imgs/pic.png"), cv2.COLOR_BGR2RGB)
    # # for i in range(30):
    # #     print('------------', i, '------------')
    # expose.process_frame(frame)

    frame = cv2.cvtColor(
        cv2.imread("human_3d/expose/sample_imgs/imgs/pic.png"), cv2.COLOR_BGR2RGB
    )
    # frame = cv2.resize(frame, (500, 500))
    expose.process_frame(frame)
