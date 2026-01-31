import os
import numpy as np
import cv2

# Keeping outputs next to this script for convenience
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MAP_PATH = os.path.join(SCRIPT_DIR, "map_obstacles.png")

STEP_SIZE = 50
MAX_ITERATIONS = 15000


def remove_if_exists(path):
    # Removing an existing file to guarantee overwriting behavior
    if os.path.exists(path):
        os.remove(path)


def smoothing(path, map_img):
    # Building a shorter path by skipping intermediate points when line-of-sight exists
    final_path = []
    i = 0
    final_path.append(path[i])
    path_len = len(path)

    while i < path_len - 1:
        j = i + 1
        max_j = i + 1

        while j < path_len:
            if collision_check(path[i], path[j], map_img):
                max_j = j
            j += 1

        final_path.append(path[max_j])
        i = max_j

    return final_path


def collision_check(nearest_node, new_node, map_img):
    # Checking collision along a straight-line segment between two nodes
    height, width = map_img.shape
    r1, c1 = nearest_node
    r2, c2 = new_node

    length = np.hypot((r2 - r1), (c2 - c1))
    num_steps = max(int(length * 2), 30)

    i = 0
    while i <= num_steps:
        ds = i / num_steps
        r = r1 + ds * (r2 - r1)
        c = c1 + ds * (c2 - c1)

        r = int(r)
        c = int(c)

        if r < 0 or r >= height or c < 0 or c >= width:
            return False
        if map_img[r, c] == 0:
            return False

        i += 1

    return True


def steer(nearest_node, sample):
    # Stepping from nearest_node toward sample with a fixed step size
    r, c = nearest_node
    dr = sample[0] - nearest_node[0]
    dc = sample[1] - nearest_node[1]
    dist = np.hypot(dr, dc)

    if dist == 0:
        return None

    scale = STEP_SIZE / dist
    new_r = r + dr * scale
    new_c = c + dc * scale

    return (int(round(new_r)), int(round(new_c)))


def search_closest_idx(nodes, sample):
    # Finding the closest existing node in the tree to the random sample
    min_dist = np.inf
    idx = -1

    for i in range(len(nodes)):
        x1 = nodes[i][0] - sample[0]
        x2 = nodes[i][1] - sample[1]
        dist = np.hypot(x1, x2)
        if dist < min_dist:
            min_dist = dist
            idx = i

    return idx


def sample_random_free_point(map_img, goal):
    # Sampling free points while occasionally biasing toward the goal
    height, width = map_img.shape

    while True:
        p = np.random.rand()

        if p > 0.80:
            r, c = goal
        else:
            r = np.random.randint(0, height)
            c = np.random.randint(0, width)

        if map_img[r, c] != 0:
            return (r, c)


def live_rrt_visualization(vis, parent, node, start, goal, video_writer=None, write_frame=True):
    # Drawing edges and nodes live while keeping your same colors
    r1, c1 = parent
    r2, c2 = node

    cv2.line(vis, (c1, r1), (c2, r2), (255, 150, 150), 1)
    cv2.circle(vis, (c2, r2), 2, (0, 255, 0), -1)

    cv2.circle(vis, (start[1], start[0]), 5, (255, 0, 0), -1)
    cv2.circle(vis, (goal[1], goal[0]), 5, (0, 0, 255), -1)

    cv2.imshow("RRT Live", vis)
    cv2.waitKey(1)

    if video_writer is not None and write_frame:
        video_writer.write(vis)


def build_final_path_vis(map_img, path, start, goal):
    # Rendering the final path image using your same colors
    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    for i in range(len(path) - 1):
        r1, c1 = path[i]
        r2, c2 = path[i + 1]
        cv2.line(vis, (c1, r1), (c2, r2), (0, 0, 255), 2)

    cv2.circle(vis, (start[1], start[0]), 5, (255, 0, 0), -1)
    cv2.circle(vis, (goal[1], goal[0]), 5, (0, 0, 255), -1)

    return vis


def visualize_final_path(map_img, path, start, goal, window_name="RRT Final Path"):
    # Showing the final path window while returning the image for saving
    vis = build_final_path_vis(map_img, path, start, goal)

    cv2.imshow(window_name, vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return vis


def rrt_algo(map_img, start, goal, video_writer=None, live_frame_write=True):
    # Growing an RRT until reaching the goal or exhausting iterations
    tree_nodes = [start]
    parents = [-1]

    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    for _ in range(MAX_ITERATIONS):
        random_sample = sample_random_free_point(map_img, goal)
        index = search_closest_idx(tree_nodes, random_sample)
        nearest_node = tree_nodes[index]

        new_node = steer(nearest_node, random_sample)
        if new_node is None:
            continue

        checker = collision_check(nearest_node, new_node, map_img)
        if not checker:
            continue

        tree_nodes.append(new_node)
        parents.append(index)

        live_rrt_visualization(
            vis, nearest_node, new_node, start, goal,
            video_writer=video_writer, write_frame=live_frame_write
        )

        # Attempting to connect the goal when close enough
        if (np.hypot(new_node[0] - goal[0], new_node[1] - goal[1]) < 5) and collision_check(new_node, goal, map_img):
            new_node_idx = len(tree_nodes) - 1

            tree_nodes.append(goal)
            parents.append(new_node_idx)

            live_rrt_visualization(
                vis, new_node, goal, start, goal,
                video_writer=video_writer, write_frame=live_frame_write
            )
            break

    # Reconstructing the raw path by following parents back to the root
    path = []
    idx = len(tree_nodes) - 1
    while idx != -1:
        path.append(tree_nodes[idx])
        idx = parents[idx]
    path.reverse()

    final_path = smoothing(path, map_img)

    return final_path, path


def load_map_and_check_poses(start, goal, map_path=MAP_PATH):
    # Loading map relative to this script and validating start and goal
    map_img = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError(f"Please check the map path, map not loaded: {map_path}")

    height, width = map_img.shape

    if (start[0] < 0 or start[0] >= height or start[1] < 0 or start[1] >= width) or map_img[start] == 0:
        raise RuntimeError("Start pose is inside the obstacle or out of bounds, please check.")
    if (goal[0] < 0 or goal[0] >= height or goal[1] < 0 or goal[1] >= width) or map_img[goal] == 0:
        raise RuntimeError("Goal pose is inside the obstacle or out of bounds, please check.")

    return map_img


def main():
    # Defining start and goal coordinates and running the planner
    start = (10, 10)
    start = (start[1], start[0])

    goal = (478, 487)
    goal = (goal[1], goal[0])

    map_img = load_map_and_check_poses(start, goal)
    height, width = map_img.shape

    # Naming outputs with fixed filenames and removing old outputs to guarantee overwriting
    video_filename = os.path.join(RESULTS_DIR, "rrt_exploration.mp4")
    raw_nodes_filename = os.path.join(RESULTS_DIR, "rrt_path_nodes.txt")
    smooth_nodes_filename = os.path.join(RESULTS_DIR, "rrt_smoothed_path_nodes.txt")
    raw_img_filename = os.path.join(RESULTS_DIR, "rrt_final_path.png")
    smooth_img_filename = os.path.join(RESULTS_DIR, "rrt_smoothed_path.png")

    remove_if_exists(video_filename)
    remove_if_exists(raw_nodes_filename)
    remove_if_exists(smooth_nodes_filename)
    remove_if_exists(raw_img_filename)
    remove_if_exists(smooth_img_filename)

    fps = 15
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))

    # Running the planner while recording exploration
    smooth_path, raw_path = rrt_algo(map_img, start, goal, video_writer=video_writer, live_frame_write=True)

    # Saving raw and smoothed node lists
    if raw_path:
        with open(raw_nodes_filename, "w") as f:
            for node in raw_path:
                f.write(f"{node}\n")

    if smooth_path:
        with open(smooth_nodes_filename, "w") as f:
            for node in smooth_path:
                f.write(f"{node}\n")

    # Saving raw and smoothed final path images
    if raw_path:
        raw_vis = build_final_path_vis(map_img, raw_path, start, goal)
        cv2.imwrite(raw_img_filename, raw_vis)

    if smooth_path:
        smooth_vis = build_final_path_vis(map_img, smooth_path, start, goal)
        cv2.imwrite(smooth_img_filename, smooth_vis)

    # Holding the last frame in the video for clarity
    if video_writer is not None:
        last_vis = None

        if smooth_path:
            last_vis = cv2.imread(smooth_img_filename)
        elif raw_path:
            last_vis = cv2.imread(raw_img_filename)

        if last_vis is not None:
            for _ in range(25):
                video_writer.write(last_vis)

        video_writer.release()

    # Showing visual outputs in windows
    if raw_path:
        visualize_final_path(map_img, raw_path, start, goal, window_name="RRT Final Path (Raw)")
    if smooth_path:
        visualize_final_path(map_img, smooth_path, start, goal, window_name="RRT Final Path (Smoothed)")

    # Printing only file-saving confirmations
    print(f"Saved exploration video to: {video_filename}")
    print(f"Saved raw path nodes to: {raw_nodes_filename}")
    print(f"Saved smoothed path nodes to: {smooth_nodes_filename}")
    print(f"Saved raw path image to: {raw_img_filename}")
    print(f"Saved smoothed path image to: {smooth_img_filename}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
