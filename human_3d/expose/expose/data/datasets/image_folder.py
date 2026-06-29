# -*- coding: utf-8 -*-

# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# You can only use this computer program if you have closed
# a license agreement with MPG or you get the right to use the computer
# program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and
# liable to prosecution.
#
# Copyright©2020 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# Contact: ps-license@tuebingen.mpg.de

import sys
import os
import os.path as osp

import time

import numpy as np
import torch
import torch.utils.data as dutils

from loguru import logger

from ..utils import bbox_to_center_scale

from human_3d.expose.expose.utils.img_utils import read_img
from human_3d.expose.expose.data.targets import BoundingBox

EXTS = [".jpg", ".jpeg", ".png"]


class ImageFolder(dutils.Dataset):
    def __init__(self, data_folder=None, transforms=None, frame=None, **kwargs):
        super(ImageFolder, self).__init__()

        self.frame = frame
        self.transforms = transforms
        if self.frame is None:
            paths = []
            if os.path.isdir(data_folder):
                data_folder = osp.expandvars(data_folder)
                for fname in os.listdir(data_folder):
                    if not any(fname.endswith(ext) for ext in EXTS):
                        continue
                    paths.append(osp.join(data_folder, fname))
            # if path of image:
            else:
                paths.append(data_folder)
            self.paths = np.stack(paths)
        else:
            self.paths = None

    def __len__(self):
        if self.frame is not None:
            return 1
        else:
            return len(self.paths)

    def __getitem__(self, index):
        if self.frame is not None:
            img = self.frame
            if img.dtype == np.uint8:
                img = img.astype(np.float32) / 255.0
            if self.transforms is not None:
                img = self.transforms(img)

            return {
                "images": img,
            }

        if self.paths is not None:
            img = read_img(self.paths[index])
            if self.transforms is not None:
                img = self.transforms(img)

            return {"images": img, "paths": self.paths[index]}


class ImageFolderWithBoxes(dutils.Dataset):
    def __init__(
        self, img_paths, bboxes, transforms=None, scale_factor=1, frame=None, **kwargs
    ):
        super(ImageFolderWithBoxes, self).__init__()

        self.transforms = transforms
        self.frame = frame
        if self.frame is None:
            self.paths = np.stack(img_paths)
        else:
            self.paths = None
        if len(bboxes) > 0:
            self.bboxes = np.stack(bboxes)
            self.scale_factor = scale_factor
        else:
            self.bboxes = []
            self.scale_factor = []

    def __len__(self):
        return len(self.bboxes)

    def __getitem__(self, index):
        if self.frame is not None:
            img = self.frame
            if img.dtype == np.uint8:
                img = img.astype(np.float32) / 255.0
        if self.paths is not None:
            img = read_img(self.paths[index])

        bbox = self.bboxes[index]

        target = BoundingBox(bbox, size=img.shape)

        center, scale, bbox_size = bbox_to_center_scale(
            bbox, dset_scale_factor=self.scale_factor
        )
        target.add_field("bbox_size", bbox_size)
        target.add_field("orig_bbox_size", bbox_size)
        target.add_field("orig_center", center)
        target.add_field("center", center)
        target.add_field("scale", scale)

        if self.frame is not None:
            fname = "frame_out"
            target.add_field("fname", f"{fname}_{index:03d}")
        else:
            _, fname = osp.split(self.paths[index])
            target.add_field("fname", f"{fname}_{index:03d}")

        if self.transforms is not None:
            full_img, cropped_image, target = self.transforms(img, target)

        return full_img, cropped_image, target, index

    # def __getitem__(self, index):
    #     img = None
    #     if self.frame is not None:
    #         img = self.frame
    #         if img.dtype == np.uint8:
    #             img = img.astype(np.float32) / 255.0
    #     # if self.paths is not None:
    #         # img = read_img(self.paths[index])
    #     cropped_images = []
    #     full_imgs = []
    #     targets_ = []
    #     for index in range(len(self.bboxes)):
    #         bbox = self.bboxes[index]
    #
    #         target = BoundingBox(bbox, size=img.shape)
    #
    #         center, scale, bbox_size = bbox_to_center_scale(
    #             bbox, dset_scale_factor=self.scale_factor)
    #         target.add_field('bbox_size', bbox_size)
    #         target.add_field('orig_bbox_size', bbox_size)
    #         target.add_field('orig_center', center)
    #         target.add_field('center', center)
    #         target.add_field('scale', scale)
    #
    #         if self.frame is not None:
    #             fname = 'frame_out'
    #             target.add_field('fname', f'{fname}_{index:03d}')
    #         else:
    #             _, fname = osp.split(self.paths[index])
    #             target.add_field('fname', f'{fname}_{index:03d}')
    #
    #         if self.transforms is not None:
    #             full_img, cropped_image, target = self.transforms(img, target)
    #
    #         cropped_images.append(cropped_image)
    #         targets_.append(target)
    #         full_imgs.append(full_img)
    #
    #     cropped_images = np.stack(cropped_images)
    #     full_imgs = np.stack(full_img)
    #
    #     return full_imgs, cropped_images, targets_, index
