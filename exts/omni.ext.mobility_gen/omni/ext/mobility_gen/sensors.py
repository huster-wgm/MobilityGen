# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
from typing import Tuple


import omni.replicator.core as rep
from isaacsim.core.prims import SingleXFormPrim as XFormPrim


from omni.ext.mobility_gen.utils.global_utils import get_stage
from omni.ext.mobility_gen.utils.stage_utils import stage_add_usd_ref
from omni.ext.mobility_gen.common import Module, Buffer


class Sensor(Module):

    def build(self, prim_path: str):
        raise NotImplementedError

    def attach(self, prim_path: str):
        raise NotImplementedError


class Camera(Sensor):

    def __init__(self,
                 prim_path: str,
                 resolution: Tuple[int, int]
                 ):

        self._prim_path = prim_path
        self._resolution = resolution
        self._render_product = None
        self._rgb_annotator = None
        self._segmentation_annotator = None
        self._instance_id_segmentation_annotator = None
        self._normals_annotator = None
        self._depth_annotator = None
        self._xform_prim = XFormPrim(self._prim_path)

        self.rgb_image = Buffer(tags=["rgb"])
        self.segmentation_image = Buffer(tags=["segmentation"])
        self.segmentation_info = Buffer()
        self.depth_image = Buffer(tags=["depth"])
        self.instance_id_segmentation_image = Buffer(tags=["segmentation"])
        self.instance_id_segmentation_info = Buffer()
        self.normals_image = Buffer(tags=['normals'])
        self.position = Buffer()
        self.orientation = Buffer()

    def enable_rendering(self):

        self._render_product = rep.create.render_product(
            self._prim_path,
            self._resolution,
            force_new=False
        )

    def disable_rendering(self):
        if self._render_product is None:
            return

        if self._rgb_annotator is not None:
            self._rgb_annotator.detach()
            self._rgb_annotator = None

        if self._segmentation_annotator is not None:
            self._segmentation_annotator.detach()
            self._segmentation_annotator = None

        if self._depth_annotator is not None:
            self._depth_annotator.detach()
            self._depth_annotator = None

        self._render_product.destroy()
        self._render_product = None

    def enable_rgb_rendering(self):
        if self._render_product is None:
            self.enable_rendering()
        if self._rgb_annotator is not None:
            return
        self._rgb_annotator = rep.AnnotatorRegistry.get_annotator("LdrColor")
        self._rgb_annotator.attach(self._render_product)

    def enable_segmentation_rendering(self):
        if self._render_product is None:
            self.enable_rendering()
        if self._segmentation_annotator is not None:
            return
        self._segmentation_annotator = rep.AnnotatorRegistry.get_annotator(
            "semantic_segmentation", init_params=dict(colorize=False)
        )
        self._segmentation_annotator.attach(self._render_product)

    def enable_instance_id_segmentation_rendering(self):
        if self._render_product is None:
            self.enable_rendering()
        if self._instance_id_segmentation_annotator is not None:
            return
        self._instance_id_segmentation_annotator = rep.AnnotatorRegistry.get_annotator(
            "instance_id_segmentation", init_params=dict(colorize=False)
        )
        self._instance_id_segmentation_annotator.attach(self._render_product)

    def enable_depth_rendering(self):
        if self._render_product is None:
            self.enable_rendering()
        if self._depth_annotator is not None:
            return
        self._depth_annotator = rep.AnnotatorRegistry.get_annotator(
            "distance_to_camera"
        )
        self._depth_annotator.attach(self._render_product)

    def enable_normals_rendering(self):
        if self._render_product is None:
            self.enable_rendering()
        if self._normals_annotator is not None:
            return
        self._normals_annotator = rep.AnnotatorRegistry.get_annotator(
            "normals"
        )
        self._normals_annotator.attach(self._render_product)

    def update_state(self):
        if self._rgb_annotator is not None:
            self.rgb_image.set_value(
                self._rgb_annotator.get_data()[:, :, :3]
            )
        if self._segmentation_annotator is not None:
            data = self._segmentation_annotator.get_data()
            seg_image = data['data']
            seg_info = data['info']
            self.segmentation_image.set_value(seg_image)
            self.segmentation_info.set_value(seg_info)

        if self._depth_annotator is not None:
            self.depth_image.set_value(
                self._depth_annotator.get_data()
            )

        if self._instance_id_segmentation_annotator is not None:
            data = self._instance_id_segmentation_annotator.get_data()
            id_seg_image = data['data']
            id_seg_info = data['info']
            self.instance_id_segmentation_image.set_value(id_seg_image)
            self.instance_id_segmentation_info.set_value(id_seg_info)

        if self._normals_annotator is not None:
            data = self._normals_annotator.get_data()
            self.normals_image.set_value(data)

        position, orientation = self._xform_prim.get_world_pose()
        self.position.set_value(position)
        self.orientation.set_value(orientation)

        super().update_state()


class Lidar(Sensor):
    def __init__(self,
                 prim_path: str,
                 point_cloud_resolution: int,
                 max_distance: float = 100.0,
                 horizontal_fov: float = 360.0,
                 vertical_fov: float = 40.0
                 ):
        self._prim_path = prim_path
        self._point_cloud_resolution = point_cloud_resolution
        self._max_distance = max_distance
        self._horizontal_fov = horizontal_fov
        self._vertical_fov = vertical_fov
        self._lidar_sensor = None
        self._xform_prim = XFormPrim(self._prim_path)

        self.point_cloud = Buffer(tags=["point_cloud"])
        self.position = Buffer()
        self.orientation = Buffer()

    def enable(self):
        if self._lidar_sensor is not None:
            return
        # 创建Lidar传感器
        from omni.isaac.sensor import LidarRtx
        self._lidar_sensor = LidarRtx(prim_path=self._prim_path)
        self._lidar_sensor.initialize()
        self._lidar_sensor.set_properties(
            horizontal_fov=self._horizontal_fov,
            vertical_fov=self._vertical_fov,
            max_distance=self._max_distance,
            resolution=self._point_cloud_resolution
        )

    def disable(self):
        if self._lidar_sensor is None:
            return
        self._lidar_sensor.cleanup()
        self._lidar_sensor = None

    def update_state(self):
        if self._lidar_sensor is None:
            return
        # 获取点云数据
        point_cloud = self._lidar_sensor.get_current_frame()
        self.point_cloud.set_value(point_cloud)

        position, orientation = self._xform_prim.get_world_pose()
        self.position.set_value(position)
        self.orientation.set_value(orientation)
        super().update_state()


# =========================================================
#  FINAL CLASSES
# =========================================================


class HawkCamera(Sensor):

    usd_url: str = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.2/Isaac/Sensors/LeopardImaging/Hawk/hawk_v1.1_nominal.usd"
    resolution: Tuple[int, int] = (960, 600)
    left_camera_path: str = "left/camera_left"
    right_camera_path: str = "right/camera_right"

    def __init__(self,
                 left: Camera,
                 right: Camera
                 ):
        self.left = left
        self.right = right

    @classmethod
    def build(cls, prim_path: str) -> "HawkCamera":

        stage = get_stage()

        stage_add_usd_ref(
            stage=stage,
            path=prim_path,
            usd_path=cls.usd_url
        )

        return cls.attach(prim_path)

    @classmethod
    def attach(cls, prim_path: str) -> "HawkCamera":

        left_camera = Camera(os.path.join(
            prim_path, cls.left_camera_path), cls.resolution)
        right_camera = Camera(os.path.join(
            prim_path, cls.right_camera_path), cls.resolution)

        return HawkCamera(left_camera, right_camera)


class HesaiXT32(Lidar):
    """HESAI XT-32 LiDAR sensor implementation"""
    usd_url: str = "/media/go-hiroaki/WORK/Robotics/Sim/Assets/Isaac/4.5/Isaac/Sensors/HESAI/XT-32.usd"

    # XT-32 specific parameters (typical values for 32-channel LiDAR)
    channels: int = 32
    max_distance: float = 120.0  # meters
    min_distance: float = 0.1  # meters
    horizontal_fov: float = 360.0  # degrees
    vertical_fov: float = 25.0  # degrees
    rotation_frequency: float = 10.0  # Hz
    point_cloud_resolution: int = 200000  # points per second

    @classmethod
    def build(cls, prim_path: str) -> "HesaiXT32":
        """Builds HESAI XT-32 LiDAR by loading USD asset and initializing sensor"""
        stage = get_stage()

        # Load HESAI XT-32 USD asset
        stage_add_usd_ref(
            prim_path,
            cls.usd_url
        )

        # Initialize LiDAR with XT-32 specific parameters
        lidar = cls(
            prim_path=prim_path,
            point_cloud_resolution=cls.point_cloud_resolution,
            max_distance=cls.max_distance,
            horizontal_fov=cls.horizontal_fov,
            vertical_fov=cls.vertical_fov
        )
        lidar.enable()
        return lidar

    def update_state(self):
        super().update_state()
        # Add XT-32 specific data processing if needed
        if self._lidar_sensor is not None:
            # Example: Get intensity data if supported by the sensor
            # intensity = self._lidar_sensor.get_intensity_data()
            # self.intensity_data.set_value(intensity)
            pass
