#
# file   CS490_assignment3.py 
# brief  Purdue University Fall 2023 CS490 robotics Assignment3 - 
#        Integrating Motion model and Observation model for localization
# date   2023-10-1
#

from helper_functions import *
import numpy as np
import matplotlib.pyplot as plt

DT = 0.5

def calc_motion_model(v, w) -> (float, float, float):
    a = w * DT
    dist = 0
    R = 0
    if a != 0:
        R = v * DT / a
    dist = v * DT if R == 0 else R * math.sin(a / 2)
    dx = dist * math.cos(a / 2)
    dy = dist * math.sin(a / 2)

    return dx, dy, a


# Question 1 - feature-based localization
# ****************************************************************************************
def estimate_transform(left_list, right_list, fix_scale=False) -> (float, float, float, float, float):
    # (scale, cos ϕ, sin ϕ, tx, ty)
    # r is ground truth, l is local
    assert len(left_list) == len(right_list) and len(left_list) != 0 and len(right_list) != 0

    l_avg = np.mean(left_list, axis=0)
    r_avg = np.mean(right_list, axis=0)

    l_centered = left_list - l_avg
    r_centered = right_list - r_avg

    scale = 1.0
    if not fix_scale:
        sum_right = 0.0
        for x, y in r_centered:
            sum_right += x * x + y * y
        sum_left = 0.0
        for x, y in l_centered:
            sum_left += x * x + y * y
        scale = sqrt(sum_right / sum_left)

    cos_a = 0
    sin_a = 0

    for (l, r) in zip(l_centered, r_centered):
        cos_a += l[0] * r[0] + l[1] * r[1]  # lx * rx + ly * ry
        sin_a += l[0] * r[1] - l[1] * r[0]  # lx * ry - rx * ly

    magnitude = sqrt(cos_a * cos_a + sin_a * sin_a)
    cos_a /= magnitude
    sin_a /= magnitude

    t = r_avg - scale * np.array([[cos_a, -sin_a], [sin_a, cos_a]]) @ l_avg
    t = t.flatten()

    return scale, cos_a, sin_a, t[0], t[1]


def transform_estimate_and_correction(robot_node_list, robot_motion):
    total_transform = (1.0, 1.0, 0.0, 0.0, 0.0)
    prev_pose = (1, 0, 0)
    for robot_node, motion in zip(robot_node_list, robot_motion):
        uncorrected_pose = (robot_node.x_, robot_node.y_, robot_node.theta_)
        corrected_pose = correct_pose(uncorrected_pose, total_transform)
        robot_node.x_ = corrected_pose[0]
        robot_node.y_ = corrected_pose[1]
        robot_node.theta_ = corrected_pose[2]

        # also transform landmarks
        for i, landmark in enumerate(robot_node.landmark_):
            corrected_landmark = apply_transform(total_transform, landmark)
            robot_node.landmark_[i] = corrected_landmark
        pair_landmarks([robot_node])

        if len(robot_node.pairs_) > 1:
            left_list = []
            right_list = []
            for (local_idx, gt_index) in robot_node.pairs_:  # local vs ground truth
                left_list.append(robot_node.landmark_[local_idx])
                right_list.append(gt_landmark[gt_index])

            new_transform = estimate_transform(left_list, right_list)
            # (scale, cos_a, sin_a, tx, ty) = new_transform
            # print('scale:', scale)
            # print('cos_a:', cos_a)
            # print('sin_a:', sin_a)
            # print('tx:', tx)
            # print('ty:', ty)
            new_pose = correct_pose((robot_node.x_, robot_node.y_, robot_node.theta_), new_transform)

            # update pose
            robot_node.x_ = new_pose[0]
            robot_node.y_ = new_pose[1]
            robot_node.theta_ = new_pose[2]

            total_transform = concatenate_transform(total_transform, new_transform)
        else:
            v = motion[0]
            w = motion[1]
            dx, dy, a = calc_motion_model(v, w)

            cos_prev_theta = math.cos(prev_pose[2])
            sin_prev_theta = math.sin(prev_pose[2])

            robot_node.x_ = prev_pose[0] + dx * cos_prev_theta - dy * sin_prev_theta
            robot_node.y_ = prev_pose[1] + dx * sin_prev_theta + dy * cos_prev_theta
            robot_node.theta_ = prev_pose[2] + a

        prev_pose = (robot_node.x_, robot_node.y_, robot_node.theta_)


# ****************************************************************************************


# Question 2 - featureless localization
# ****************************************************************************************
def get_subsample_rays(robot_node):
    VIS = False
    SUB_ARRAY_FACTOR = 10
    points = []
    start_angle = robot_node.lidar_[0]
    delta_angle = robot_node.lidar_[2]

    for i in range(3, len(robot_node.lidar_), SUB_ARRAY_FACTOR):
        dist = robot_node.lidar_[i]
        angle = start_angle + (i - 3) * delta_angle + robot_node.theta_
        x = robot_node.x_ + dist * math.cos(angle)
        y = robot_node.y_ + dist * math.sin(angle)
        points.append((x, y))

    if VIS:
        x_coords, y_coords = zip(*points)

        plt.scatter(x_coords, y_coords, c='blue', marker='.', s=5)
        plt.xlim([-0.5, 6.5])
        plt.ylim([-3.5, 3.5])
        plt.pause(0.1)
        plt.clf()
    return points


def get_corresponding_points_on_boundary(points):
    VIS = False
    THRESHOLD = 0.1
    lidar_pts = []
    boundary_pts = []
    for point in points:
        if THRESHOLD > point[0] > -THRESHOLD:
            lidar_pts.append(point)
            boundary_pts.append((0, point[1]))
        elif 6 - THRESHOLD < point[0] < 6 + THRESHOLD:
            lidar_pts.append(point)
            boundary_pts.append((6, point[1]))
        elif -3 + THRESHOLD > point[1] > -3 - THRESHOLD:
            lidar_pts.append(point)
            boundary_pts.append((point[0], -3))
        elif 3 - THRESHOLD < point[1] < 3 + THRESHOLD:
            lidar_pts.append(point)
            boundary_pts.append((point[0], 3))

    if VIS and lidar_pts:
        x_coords, y_coords = zip(*lidar_pts)
        wall_x, wall_y = zip(*boundary_pts)
        plt.scatter(x_coords, y_coords, c='blue', marker='.', s=5)
        plt.scatter(wall_x, wall_y, c='red', marker='.', s=5)
        plt.xlim([-0.5, 6.5])
        plt.ylim([-3.5, 3.5])
        plt.pause(0.1)
        plt.clf()

    return lidar_pts, boundary_pts


def get_icp_transform(points, frame, iterations=100):
    VIS = False
    transform = (1.0, 1.0, 0.0, 0.0, 0.0)
    for i in range(iterations):
        lidar_pts, boundary_pts = get_corresponding_points_on_boundary(points) #left, right

        iter_transform = estimate_transform(lidar_pts, boundary_pts, True)
        for pt_idx, point in enumerate(points):
            transformed_pt = apply_transform(iter_transform, point)
            points[pt_idx] = transformed_pt
            # transform = concatenate_transform(transform, iter_transform)
        transform = concatenate_transform(transform, iter_transform)
        if VIS and lidar_pts and (i % 10 == 0 or i in [0, 1, 2, 3, 4, 5]):
            x_coords, y_coords = zip(*points)
            plt.scatter(x_coords, y_coords, c='blue', marker='.', s=5)
            plt.title(f"icp frame: {frame} - {i}")
            plt.xlim([-0.5, 6.5])
            plt.ylim([-3.5, 3.5])
            plt.pause(0.05)
            plt.clf()
    return transform


def featureless_transform_estimate_and_correction(robot_node_list, robot_motion):
    total_transform = (1.0, 1.0, 0.0, 0.0, 0.0)
    for i, robot_node in enumerate(robot_node_list):
        uncorrected_pose = (robot_node.x_, robot_node.y_, robot_node.theta_)
        pre_corrected_pose = correct_pose(uncorrected_pose, total_transform)

        # update pose[t] to previous tranformation
        robot_node.x_ = pre_corrected_pose[0]
        robot_node.y_ = pre_corrected_pose[1]
        robot_node.theta_ = pre_corrected_pose[2]

        ray_points = get_subsample_rays(robot_node)
        new_transform = get_icp_transform(ray_points, i,100)
        # print(new_transform)

        corrected_pose = correct_pose(pre_corrected_pose, new_transform)
        # print(corrected_pose)
        robot_node.x_ = corrected_pose[0]
        robot_node.y_ = corrected_pose[1]
        robot_node.theta_ = corrected_pose[2]

        #accumlate transform
        total_transform = concatenate_transform(total_transform, new_transform)
        # print(total_transform)


# ****************************************************************************************


if __name__ == '__main__':
    # please don't change existing code in this main function
    # check what you need to implement for each each function in the handout

    # correct implementation of all functions of assignment2 are provided
    # ************************************************************************************
    gt_location = location_reader('location.txt')
    robot_motion = robot_motion_reader('robot_motion.txt')
    robot_node_list = motion_model_calculation(robot_motion)

    lidar_data = lidar_scan_reader(robot_node_list, 'lidar_scan.txt')

    robot_node_list_feature_based = copy.deepcopy(robot_node_list)

    robot_node_list_featureless = copy.deepcopy(robot_node_list)

    landmark_detection(robot_node_list_feature_based)

    pair_landmarks(robot_node_list_feature_based)
    # ************************************************************************************

    # Question 1
    transform_estimate_and_correction(robot_node_list_feature_based, robot_motion)
    draw_robot_trajectory(robot_node_list_feature_based, gt_location)

    # Question 2
    featureless_transform_estimate_and_correction(robot_node_list_featureless, robot_motion)
    draw_robot_trajectory(robot_node_list_featureless, gt_location)
