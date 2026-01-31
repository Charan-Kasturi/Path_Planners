import os
import cv2
import heapq
import numpy as np

# Keeping outputs next to this script for convenience
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

step_size = 30
all_traces = []

THETA_BINS = 72
THETA_BIN_SIZE = 2 * np.pi / THETA_BINS


def remove_if_exists(path):
    # Removing an existing file to guarantee overwriting behavior
    if os.path.exists(path):
        os.remove(path)


def theta_to_bin(theta):
    # Wrapping theta into [0, 2pi) and binning it
    theta = theta % (2 * np.pi)
    return int(theta / THETA_BIN_SIZE)


def angle_diff(a, b):
    # Computing smallest angular distance
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def compute_hueristic(goal, key):
    # Using Euclidean distance as heuristic (row/col plane)
    return np.hypot(goal[0] - key[0], goal[1] - key[1])


def compute_cost_to_go(current_key, cost_so_far, cost_map, neighbor_key):
    # Accumulating cost with step length and inflated costmap penalty
    return cost_so_far[current_key] + step_size + cost_map[neighbor_key[0], neighbor_key[1]]


def move_calc(cell, sign, min_radius, direction=1):
    # Integrating a short motion segment while collecting trace points
    r, c, theta = cell
    trace = []

    steps = 30
    ds = step_size / steps

    if direction == 0:
        # Moving straight without changing heading
        for _ in range(steps):
            r += ds * np.sin(theta)
            c += ds * np.cos(theta)
            trace.append((int(round(r)), int(round(c))))
    else:
        # Moving along an arc while updating heading gradually
        for _ in range(steps):
            r += ds * np.sin(theta)
            c += ds * np.cos(theta)
            theta += sign * (ds / min_radius)
            trace.append((int(round(r)), int(round(c))))

    return (int(round(r)), int(round(c)), theta, trace)


Goal_vicinity = 10
Goal_angle_threshold = 30


def left(pose):
    # Turning left with a fixed radius
    return move_calc(pose, sign=1, min_radius=45)


def straight(pose):
    # Going straight by using infinite radius
    return move_calc(pose, sign=1, min_radius=np.inf, direction=0)


def right(pose):
    # Turning right with a fixed radius
    return move_calc(pose, sign=-1, min_radius=45)


moves = [left, straight, right]


def a_star_algo(start, goal, map_img, cost_map, video_writer=None, live_frame_write=True, draw_every=25):
    height, width = map_img.shape

    # Initializing A* bookkeeping
    priority_queue = []
    closed_set = set()
    cost_so_far = {}
    parent = {}
    edge_trace = {}

    start_key = (start[0], start[1], theta_to_bin(start[2]))
    cost_so_far[start_key] = 0.0

    # Seeding queue with start
    h = compute_hueristic(goal, start_key)
    heapq.heappush(priority_queue, (h, start_key, start))

    final_key = None
    expansions = 0

    # Expanding until reaching the goal condition or exhausting the queue
    while priority_queue:
        _, current_key, current_pose = heapq.heappop(priority_queue)

        if current_key in closed_set:
            continue
        closed_set.add(current_key)

        # Checking goal condition using position + heading tolerance
        if (
            np.hypot(goal[0] - current_pose[0], goal[1] - current_pose[1]) < Goal_vicinity
            and angle_diff(goal[2], current_pose[2]) < np.deg2rad(Goal_angle_threshold)
        ):
            final_key = current_key
            break

        # Expanding neighbors by simulating motion primitives
        for move in moves:
            r, c, theta, trace = move((current_pose[0], current_pose[1], current_pose[2]))
            all_traces.append(trace)

            # Skipping neighbors leaving the map
            if not (0 <= r < height and 0 <= c < width):
                continue

            # Skipping neighbors landing inside obstacles
            if map_img[r, c] == 0:
                continue

            neighbor_key = (r, c, theta_to_bin(theta))
            new_cost = compute_cost_to_go(current_key, cost_so_far, cost_map, neighbor_key)

            # Relaxing edges when a cheaper path is found
            if neighbor_key not in cost_so_far or new_cost < cost_so_far[neighbor_key]:
                cost_so_far[neighbor_key] = new_cost
                parent[neighbor_key] = current_key
                edge_trace[neighbor_key] = trace

                f = new_cost + compute_hueristic(goal, neighbor_key)
                heapq.heappush(priority_queue, (f, neighbor_key, (r, c, theta)))

        expansions += 1

        # Drawing occasionally to keep things responsive
        if live_frame_write and (expansions % draw_every == 0):
            draw_live_exploration(
                map_img, all_traces, start, goal,
                video_writer=video_writer, write_frame=True
            )

    # Returning empty output when no path is found
    if final_key is None:
        return []

    # Reconstructing a dense path by stitching stored traces
    path = []
    k = final_key
    while k != start_key:
        trace = edge_trace[k]
        path.extend(trace[::-1])
        k = parent[k]

    path.reverse()
    return path


def draw_live_exploration(map_img, traces, start, goal, video_writer=None, write_frame=True):
    # Rendering exploration overlay while keeping your colors unchanged
    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    h, w = map_img.shape

    for trace in traces:
        for r, c in trace:
            if 0 <= r < h and 0 <= c < w:
                vis[r, c] = (255, 150, 150)

    cv2.circle(vis, (start[1], start[0]), 5, (0, 255, 0), -1)
    cv2.circle(vis, (goal[1], goal[0]), 5, (0, 0, 255), -1)

    cv2.imshow("Hybrid A* Exploration", vis)
    cv2.waitKey(1)

    if video_writer is not None and write_frame:
        video_writer.write(vis)


def build_final_path_vis(map_img, path, start, goal):
    # Rendering final path while keeping your colors unchanged
    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    for r, c in path:
        if 0 <= r < vis.shape[0] and 0 <= c < vis.shape[1]:
            vis[r, c] = (0, 0, 255)

    cv2.circle(vis, (start[1], start[0]), 6, (0, 255, 0), -1)
    cv2.circle(vis, (goal[1], goal[0]), 6, (255, 0, 0), -1)

    return vis


def visualize_path(map_img, path, start, goal, video_writer=None, show=True):
    # Displaying and optionally recording the final path visualization
    vis = build_final_path_vis(map_img, path, start, goal)

    if show:
        cv2.imshow("Final Path", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    if video_writer is not None:
        for _ in range(25):
            video_writer.write(vis)

    return vis


def build_path_on_costmap_vis(cost_map, path, start, goal):
    # Normalizing costmap for display
    cm = (cost_map / cost_map.max() * 255).astype(np.uint8) if cost_map.max() > 0 else cost_map.astype(np.uint8)
    vis = cv2.cvtColor(cm, cv2.COLOR_GRAY2BGR)

    for r, c in path:
        if 0 <= r < vis.shape[0] and 0 <= c < vis.shape[1]:
            vis[r, c] = (0, 0, 255)

    cv2.circle(vis, (start[1], start[0]), 6, (0, 255, 0), -1)
    cv2.circle(vis, (goal[1], goal[0]), 6, (255, 0, 0), -1)

    return vis


def visualize_path_on_costmap(cost_map, path, start, goal, show=True):
    # Displaying path overlay on the normalized costmap
    vis = build_path_on_costmap_vis(cost_map, path, start, goal)

    if show:
        cv2.imshow("Path on Costmap", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return vis


INFLATION_RADIUS = 15
K = 50


def costmap(map_image):
    # Building inflated costmap using a distance transform
    obstacle_mask = (map_image == 0).astype(np.uint8)
    free_space = 1 - obstacle_mask
    dist_map = cv2.distanceTransform(free_space, cv2.DIST_L2, 5)
    cost_map = np.zeros(dist_map.shape, dtype=np.float32)

    for r in range(dist_map.shape[0]):
        for c in range(dist_map.shape[1]):
            if dist_map[r, c] <= INFLATION_RADIUS:
                cost_map[r, c] = K * (1 - dist_map[r, c] / INFLATION_RADIUS)

    return cost_map


def check_poses_and_load_map(start, goal, map_path=None):
    # Loading map relative to this script unless a custom path is provided
    if map_path is None:
        map_path = os.path.join(SCRIPT_DIR, "map_obstacles.png")

    map_img = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError(f"No map found at: {map_path}")

    if map_img[start[0], start[1]] == 0:
        raise ValueError("Start inside obstacle")
    if map_img[goal[0], goal[1]] == 0:
        raise ValueError("Goal inside obstacle")

    return map_img


if __name__ == "__main__":
    # Defining start and goal states (row, col, theta)
    start = (10, 10, 42)
    start = (start[1], start[0], np.deg2rad(start[2]))

    goal = (478, 487, 45)
    goal = (goal[1], goal[0], np.deg2rad(goal[2]))

    map_img = check_poses_and_load_map(start, goal)
    cost_map = costmap(map_img)

    height, width = map_img.shape

    # Naming outputs with fixed filenames and removing old outputs to guarantee overwriting
    video_filename = os.path.join(RESULTS_DIR, "hybrid_astar_exploration.mp4")
    path_nodes_filename = os.path.join(RESULTS_DIR, "hybrid_astar_path_nodes.txt")
    path_image_filename = os.path.join(RESULTS_DIR, "hybrid_astar_final_path.png")
    path_on_costmap_filename = os.path.join(RESULTS_DIR, "hybrid_astar_path_on_costmap.png")

    remove_if_exists(video_filename)
    remove_if_exists(path_nodes_filename)
    remove_if_exists(path_image_filename)
    remove_if_exists(path_on_costmap_filename)

    fps = 15
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))

    # Running the planner while recording exploration
    path = a_star_algo(
        start, goal, map_img, cost_map,
        video_writer=video_writer,
        live_frame_write=True,
        draw_every=25
    )

    # Saving outputs when a valid path is found
    if path:
        with open(path_nodes_filename, "w") as f:
            for node in path:
                f.write(f"{node}\n")

        final_vis = build_final_path_vis(map_img, path, start, goal)
        cv2.imwrite(path_image_filename, final_vis)

        cost_vis = build_path_on_costmap_vis(cost_map, path, start, goal)
        cv2.imwrite(path_on_costmap_filename, cost_vis)

        visualize_path(map_img, path, start, goal, video_writer=video_writer, show=True)
        visualize_path_on_costmap(cost_map, path, start, goal, show=True)

    video_writer.release()

    # Printing only file-saving confirmations
    print(f"Saved exploration video to: {video_filename}")
    print(f"Saved path nodes to: {path_nodes_filename}")
    print(f"Saved final path image to: {path_image_filename}")
    print(f"Saved path-on-costmap image to: {path_on_costmap_filename}")

    cv2.destroyAllWindows()
