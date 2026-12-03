import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import cv2
import pandas as pd
import argparse
import yaml
import datetime

def decompose_projection_matrix(p):
    '''
    Shortcut to use cv2.decomposeProjectionMatrix(), which only returns k, r, t, and divides
    t by the scale, then returns it as a vector with shape (3,) (non-homogeneous)
    
    Arguments:
    p -- projection matrix to be decomposed
    
    Returns:
    k, r, t -- intrinsic matrix, rotation matrix, and 3D translation vector
    
    '''

    # Free implementation provided! You may use this function as is.
    k, r, t, _, _, _, _ = cv2.decomposeProjectionMatrix(p)
    t = (t / t[3])[:3]
    
    return k, r, t


def compute_left_disparity_map(img_left, img_right, matcher='bm', rgb=False, verbose=False):
    '''
    Takes a left and right stereo pair of images and computes the disparity map for the left
    image. Pass rgb=True if the images are RGB.
    
    Arguments:
    img_left -- image from left camera
    img_right -- image from right camera
    
    Optional Arguments:
    matcher -- (str) can be 'bm' for StereoBM or 'sgbm' for StereoSGBM matching
    rgb -- (bool) set to True if passing RGB images as input
    verbose -- (bool) set to True to report matching type and time to compute
    
    Returns:
    disp_left -- disparity map for the left camera image
    
    '''
    # Free implementation provided! You may use this function as is.

    # Feel free to read OpenCV documentation and tweak these values. These work well
    sad_window = 6
    num_disparities = sad_window*16
    block_size = 11
    matcher_name = matcher
    
    if matcher_name == 'bm':
        matcher = cv2.StereoBM_create(numDisparities=num_disparities,
                                      blockSize=block_size
                                     )
        
    elif matcher_name == 'sgbm':
        matcher = cv2.StereoSGBM_create(numDisparities=num_disparities,
                                        minDisparity=0,
                                        blockSize=block_size,
                                        P1 = 8 * 3 * sad_window ** 2,
                                        P2 = 32 * 3 * sad_window ** 2,
                                        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
                                       )
    if rgb:
        img_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        img_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
    start = datetime.datetime.now()
    disp_left = matcher.compute(img_left, img_right).astype(np.float32)/16
    end = datetime.datetime.now()
    if verbose:
        print(f'Time to compute disparity map using Stereo{matcher_name.upper()}:', end-start)
    
    return disp_left



def calc_depth_map(disp_left, k_left, t_left, t_right, rectified=True):
    '''
    Calculate depth map using a disparity map, intrinsic camera matrix, and translation vectors
    from camera extrinsic matrices (to calculate baseline). Note that default behavior is for
    rectified projection matrix for right camera. If using a regular projection matrix, pass
    rectified=False to avoid issues.
    
    Arguments:
    disp_left -- disparity map of left camera
    k_left -- intrinsic matrix for left camera
    t_left -- translation vector for left camera
    t_right -- translation vector for right camera
    
    Optional Arguments:
    rectified -- (bool) set to False if t_right is not from rectified projection matrix
    
    Returns:
    depth_map -- calculated depth map for left camera
    
    '''
    if rectified == True:
        baseline = abs(t_left[0] - t_right[0])
    else:
        baseline = np.sqrt(np.sum((t_right - t_left) ** 2))

    focal_length = k_left[0][0]
    mask = disp_left > 0

    depth_map = np.zeros(disp_left.shape)
    depth_map[mask] = (focal_length * baseline) / disp_left[mask]

    return depth_map


def stereo_2_depth(img_left, img_right, P0, P1, matcher='bm', rgb=False, verbose=False, 
                   rectified=True):
    '''
    Takes stereo pair of images and returns a depth map for the left camera. If your projection
    matrices are not rectified, set rectified=False.
    
    Arguments:
    img_left -- image of left camera
    img_right -- image of right camera
    P0 -- Projection matrix for the left camera
    P1 -- Projection matrix for the right camera
    
    Optional Arguments:
    matcher -- (str) can be 'bm' for StereoBM or 'sgbm' for StereoSGBM
    rgb -- (bool) set to True if images passed are RGB. Default is False
    verbose -- (bool) set to True to report computation time and method
    rectified -- (bool) set to False if P1 not rectified to P0. Default is True
    
    Returns:
    depth -- depth map for left camera
    
    '''
    k_l, r_l, t_l = decompose_projection_matrix(P0)
    k_r, r_r, t_r = decompose_projection_matrix(P1)

    disp_left = compute_left_disparity_map(img_left, img_right, matcher, rgb, verbose)
    depth_map = calc_depth_map(disp_left, k_l, t_l, t_r, rectified)
    
    return depth_map


def extract_features(image, detector='sift', mask=None):
    """
    Find keypoints and descriptors for the image

    Arguments:
    image -- a grayscale image

    Returns:
    kp -- list of the extracted keypoints (features) in an image
    des -- list of the keypoint descriptors in an image
    """
    feature_detector = None

    if detector == 'sift':
        feature_detector = cv2.SIFT_create() # type: ignore
    elif detector == 'orb':
        feature_detector = cv2.ORB_create() # type: ignore

    kp = feature_detector.detect(image, mask) # type: ignore
    kp, des = feature_detector.compute(image, kp) # type: ignore

    return kp, des


def match_features(des1, des2, matching='BF', detector='sift', sort=True, k=2):
    """
    Match features from two images
    
    Note : you need not implement both Brute Force and FLANN matching. Choose one of them. Although, it is recommended to learn using both.

    Arguments:
    des1 -- list of the keypoint descriptors in the first image
    des2 -- list of the keypoint descriptors in the second image
    matching -- (str) can be 'BF' for Brute Force or 'FLANN'
    detector -- (str) can be 'sift or 'orb'. Default is 'sift'
    sort -- (bool) whether to sort matches by distance. Default is True
    k -- (int) number of neighbors to match to each feature.

    Returns:
    matches -- list of matched features from two images. Each match[i] is k or less matches for 
               the same query descriptor
    """
    matcher = None

    if matching == 'BF':
        if detector == 'sift':
            matcher = cv2.BFMatcher(cv2.NORM_L2, False)
        elif detector == 'orb':
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, False)

        matches = matcher.knnMatch(des1, des2, k) # type: ignore
    elif matching == 'FLANN':
        if detector == 'sift':
            FLANN_INDEX_KDTREE = 1
            idx_pr = {
                "algorithm": FLANN_INDEX_KDTREE,
                "trees": 5
            }
            srh_pr = {
                "checks": 50
            }
        elif detector == 'orb':
            FLANN_INDEX_LSH = 6
            idx_pr = {
                "algorithm": FLANN_INDEX_LSH,
                "table_number": 6,
                "key_size": 12,
                "multi_probe_level": 1
            }
            srh_pr = {
                "checks": 51
            }

        flann = cv2.FlannBasedMatcher(idx_pr, srh_pr) # type: ignore
        matches = flann.knnMatch(des1, des2, k)

    matches_copy = []

    if sort and k > 1:
        for i in range(len(matches)): # type: ignore
            matches_copy.append(sorted(matches[i], key=lambda p: p.distance)) # type: ignore

    return matches_copy


def filter_matches_distance(matches, dist_threshold):
    """
    Filter matched features from two images by distance between the best matches

    Arguments:
    match -- list of matched features from two images
    dist_threshold -- maximum allowed relative distance between the best matches, (0.0, 1.0) 

    Returns:
    filtered_match -- list of good matches, satisfying the distance threshold
    """
    filtered = []
    for m, n in matches:
        if m.distance < (dist_threshold * n.distance):
            filtered.append(m)
   
    return filtered


def estimate_motion(match, kp1, kp2, K, depth1, max_depth=3000):
    """
    Estimate camera motion from a pair of subsequent image frames

    Arguments:
    match -- list of matched features from the pair of images
    kp1 -- list of the keypoints in the first image
    kp2 -- list of the keypoints in the second image
    K -- camera intrinsic calibration matrix 
    
    Optional arguments:
    depth1 -- Depth map of the first frame. Set to None to use Essential Matrix decomposition
    max_depth -- Threshold of depth to ignore matched features. 3000 is default

    Returns:
    rmat -- estimated 3x3 rotation matrix
    tvec -- estimated 3x1 translation vector
    image1_points -- matched feature pixel coordinates in the first image. 
                     image1_points[i] = [u, v] -> pixel coordinates of i-th match
    image2_points -- matched feature pixel coordinates in the second image. 
                     image2_points[i] = [u, v] -> pixel coordinates of i-th match
               
    """

    points2D_1 = np.array([kp1[m.queryIdx].pt for m in match]) # type: ignore
    points2D_2 = np.array([kp2[n.trainIdx].pt for n in match]) # type: ignore

    cx = K[0][2]
    cy = K[1][2]
    fx = K[0][0]
    fy = K[1][1]

    points3D = []
    valid_points_1 = []
    valid_points_2 = []

    for i, p in enumerate(points2D_1):
        u, v = p

        if 0 <= v < depth1.shape[0] and 0 <= u < depth1.shape[1]:
            z = depth1[int(v)][int(u)]

            if 0 < z < max_depth:
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy

                points3D.append([x, y, z])
                valid_points_1.append(points2D_1[i])
                valid_points_2.append(points2D_2[i])

    points3D = np.array(points3D)
    valid_points_1 = np.array(valid_points_1)
    valid_points_2 = np.array(valid_points_2)

    if len(points3D) < 5:
        return np.eye(3), np.zeros((3, 1)), points2D_1, points2D_2
    
    _, r, T, inliers = cv2.solvePnPRansac(
        points3D,
        valid_points_2,
        K,
        None, # type: ignore
    ) # type: ignore

    R, _ = cv2.Rodrigues(r)
    return R, T, valid_points_1, valid_points_2   


def get_true_pose(file_path):
    poses = []
    with open(file_path, 'r') as f:
        poses = f.readlines()

    converted_poses = []
    for pose in poses:
        pose = [float(num) for num in pose.strip('\n').split(' ')]
        pose = np.array(pose).reshape((3, 4))
        R = pose[:,:3]
        T = pose[:,3]
        qx, qy, qz, qw = rotation_to_quaternion(R)
        tx, ty, tz = T
        converted_poses.append((tx, ty, tz, qx, qy, qz, qw))

    return converted_poses


def get_camera_matrix(config):
    img_path = config['images']
    sequence = config['sequence']
    sequence = '0' + str(sequence) if sequence < 10 else str(sequence)

    calib_file = os.path.join(img_path, 'sequences', sequence, 'calib.txt')
    lines = []
    with open(calib_file, 'r') as file:
        line_0 = file.readline()[4:]
        line_1 = file.readline()[4:]
    
    line_0 = [float(num) for num in line_0.strip('\n').split(' ')]
    line_1 = [float(num) for num in line_1.strip('\n').split(' ')]
    P0 = np.array(line_0).reshape(3,4)
    P1 = np.array(line_1).reshape(3,4)
    return P0, P1


def rotation_to_quaternion(R):
    tr = R[0][0] + R[1][1] + R[2][2]

    diff_10 = (R[1][0] - R[0][1])
    diff_02 = (R[0][2] - R[2][0])
    diff_21 = (R[2][1] - R[1][2])
    add_01 = (R[0][1] + R[1][0])
    add_02 = (R[0][2] + R[2][0])
    add_12 = (R[1][2] + R[2][1])

    if tr > 0:
        deno = 2 * np.sqrt(tr + 1)
        qw = deno / 4
        qx = diff_21 / deno
        qy = diff_02 / deno
        qz = diff_10 / deno

    elif (R[0][0] > R[1][1]) and (R[0][0] > R[2][2]):
        deno = 2 * np.sqrt(1 + R[0][0] - R[1][1] - R[2][2])
        qw = diff_21 / deno
        qx = deno / 4
        qy = add_01 / deno
        qz = add_02 / deno

    elif R[1][1] > R[2][2]:
        deno = 2 * np.sqrt(1 + R[1][1] - R[0][0] - R[2][2])
        qw = diff_02 / deno
        qx = add_01 / deno
        qy = deno / 4
        qz = add_12 / deno

    else: 
        deno = 2 * np.sqrt(1 + R[2][2] - R[0][0] - R[1][1])
        qw = diff_10 / deno
        qx = add_02 / deno
        qy = add_12 / deno
        qz = deno / 4

    return (qx, qy, qz, qw)


def save_trajectory_to_csv(trajectory, file_name):
    df = pd.DataFrame(trajectory, columns=['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
    df.index.name = 'index'
    df.to_csv(file_name, index=True)


def load_img(img_name, frame, config):
    images_path = config['images'] # Path to the images
    sequence = config['sequence'] # Sequence name
    sequence = '0' + str(sequence) if sequence < 10 else str(sequence)

    base_path = os.path.join(images_path, 'sequences', sequence)

    return cv2.imread(
        os.path.join(base_path, img_name, f'{frame:06d}.png'),
        cv2.IMREAD_GRAYSCALE
    )


def compare(trajectory, length):
    print('Comparision')
    t_poses = get_true_pose('./data_odometry_gray/dataset/poses/00.txt')[:length]
    for t_pose, traj in zip(t_poses, trajectory): 
        t_pose = np.array(t_pose)
        traj = np.array(traj)
        error = np.sqrt(np.sum((t_pose - traj) ** 2))
        print('pose error', error)


def two_frame_vo(config_path):
    """Main function for stereo visual odometry using only two frames."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Camera projection matrices (hard code it since it doesn't change)
    P0, P1 = get_camera_matrix(config)

    frame_start = config['frame_start'] # This is the frame number to start with
    frame_end = frame_start + 1 # We are using only two frames

    # Load the images and poses for the two frames using the correct sequence and frame numbers
    img_l_start = load_img('image_0', frame_start, config)
    img_r_start = load_img('image_1', frame_start, config)
    img_l_end = load_img('image_0', frame_end, config)
    img_r_end = load_img('image_1', frame_end, config)
    
    trajectory = [[0,0,0,0,0,0,1]] # Initial pose

    k_left, r_left, t_left = decompose_projection_matrix(P0)
    k_right, r_right, t_right = decompose_projection_matrix(P1)

    disp_left = compute_left_disparity_map(img_l_start, img_r_start, matcher='bm')
    depth_map = calc_depth_map(disp_left, k_left, t_left, t_right)

    kp1, des1 = extract_features(img_l_start, detector='orb')
    kp2, des2 = extract_features(img_l_end, detector='orb')

    matches = match_features(des1, des2, 'FLANN', 'orb')
    matches = filter_matches_distance(matches, 0.99)

    R, T, _, _ = estimate_motion(matches, kp1, kp2, k_left, depth_map) # type: ignore
    x, y, z = T.reshape(3)
    qx, qy, qz, qw = rotation_to_quaternion(R)

    trajectory.append([x, y, z, qx, qy, qz, qw])
    
    for t in trajectory:
        print(t)

    # Comparision
    # compare(trajectory, 2)

    return trajectory


def full_svo(config_path):
    """Main function for stereo visual odometry."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    images_path = config['images'] # Path to the images
    poses_path = config['poses'] # Path to the ground truth poses
    sequence = config['sequence'] # Sequence name
    sequence = '0' + str(sequence) if sequence < 10 else str(sequence)

    frame_start = config['frame_start'] # This is the frame number to start with
    frame_end = config['frame_end'] # This is the frame number to end with
    csv_path = config.get('csv_path', './output.csv')

    # Iterate over images, poses and compute visual odometry
    trajectory = [[0,0,0,0,0,0,1]] # Initial pose
    P0, P1 = get_camera_matrix(config)
    k_left, r_left, t_left = decompose_projection_matrix(P0)
    k_right, r_right, t_right = decompose_projection_matrix(P1)
    C = np.eye(4)

    # SVO Loop between frame_start and frame_end
    for i in range(frame_start, frame_end):
        
        img_l_curr = load_img('image_0', i, config)
        img_r_curr = load_img('image_1', i, config)
        img_l_next = load_img('image_0', i+1, config)
        img_r_next = load_img('image_1', i+1, config)

        disp_left = compute_left_disparity_map(img_l_curr, img_r_curr)
        depth_map = calc_depth_map(disp_left, k_left, t_left, t_right)


        kp_curr, des_curr = extract_features(img_l_curr)
        kp_next, des_next = extract_features(img_l_next)

        matches = match_features(des_curr, des_next)
        matches = filter_matches_distance(matches, 0.8)

        R, T, _, _ = estimate_motion(matches, kp_curr, kp_next, k_left, depth_map)
        
        local_C = np.eye(4)
        local_C[:3, :3] = R
        local_C[:3, 3] = T.reshape(-1)
        C = np.matmul(C, np.linalg.inv(local_C))

        x, y, z = C[:3, 3]
        R_ = C[:3, :3]
        qx, qy, qz, qw = rotation_to_quaternion(R_)

        trajectory.append([x, y, z, qx, qy, qz, qw])

    for t in trajectory:
        print(t)

    # Save trajectory to csv
    save_trajectory_to_csv(trajectory, csv_path)

    # Comparision
    # compare(trajectory, len(trajectory))

    return trajectory



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visual Odometry App")
    parser.add_argument('--config', type=str, help='Path to the config file', required=True)
    parser.add_argument('--simple', action='store_true', help='Use only two frames')
    args = parser.parse_args()
    if args.simple:
        two_frame_vo(args.config)
    else:
        full_svo(args.config)

