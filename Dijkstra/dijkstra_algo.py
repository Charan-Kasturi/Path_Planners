import os
import heapq
import cv2
import numpy as np

# Keeping outputs next to this script for convenience
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MAP_PATH = os.path.join(SCRIPT_DIR, "map_obstacles.png")


def remove_if_exists(path):
    # Removing an existing file to guarantee overwriting behavior
    if os.path.exists(path):
        os.remove(path)


# -----------------------------
# Defining 4-connected motions
# -----------------------------
def move_up(cell):
    # Moving one cell upward in the grid
    r, c = cell
    return (r - 1, c)


def move_down(cell):
    # Moving one cell downward in the grid
    r, c = cell
    return (r + 1, c)


def move_left(cell):
    # Moving one cell to the left in the grid
    r, c = cell
    return (r, c - 1)


def move_right(cell):
    # Moving one cell to the right in the grid
    r, c = cell
    return (r, c + 1)


def cost_compute(current_cost: int) -> int:
    # Incrementing cost by a constant for grid motion
    return current_cost + 1


# -----------------------------
# Loading map and validating poses
# -----------------------------
def load_map_and_check_pose(start, goal, map_path=MAP_PATH):
    # Loading obstacle map in grayscale
    map_img = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError(f"Map not found: {map_path}")

    # Checking start and goal validity
    if map_img[start] == 0:
        raise ValueError("Start pose is inside an obstacle")
    if map_img[goal] == 0:
        raise ValueError("Goal pose is inside an obstacle")

    return map_img


# -----------------------------
# Creating a visually clean base map
# -----------------------------
def render_base(map_img):
    # Converting grayscale map to color
    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    # Softening free space and darkening obstacles
    free_mask = map_img > 0
    vis[free_mask] = (245, 245, 245)
    vis[~free_mask] = (25, 25, 25)

    return vis


def draw_live_exploration(map_img, explored_set, start, goal, video_writer=None, write_frame=True):
    # Rendering base map for the current frame
    vis = render_base(map_img)

    # Using muted and pleasant colors for exploration
    EXPLORED = (120, 120, 120)
    START = (80, 200, 120)
    GOAL = (210, 90, 210)

    # Marking explored cells
    for r, c in explored_set:
        vis[r, c] = EXPLORED

    # Drawing start and goal markers
    cv2.circle(vis, (start[1], start[0]), 7, START, -1, cv2.LINE_AA)
    cv2.circle(vis, (goal[1], goal[0]), 7, GOAL, -1, cv2.LINE_AA)

    # Displaying live exploration
    cv2.imshow("Dijkstra Live Exploration", vis)
    cv2.waitKey(1)

    # Writing frame into the video if enabled
    if video_writer is not None and write_frame:
        video_writer.write(vis)


def build_final_path_vis(map_img, path, start, goal):
    # Rendering base map for final visualization
    vis = render_base(map_img)

    # Choosing warm colors for final path
    PATH = (255, 170, 60)
    PATH_LINE = (255, 200, 120)
    START = (80, 200, 120)
    GOAL = (210, 90, 210)

    # Coloring path cells
    for r, c in path:
        vis[r, c] = PATH

    # Drawing a smooth polyline for better readability
    if len(path) >= 2:
        pts = np.array([(c, r) for r, c in path], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], False, PATH_LINE, 2, cv2.LINE_AA)

    # Drawing start and goal markers
    cv2.circle(vis, (start[1], start[0]), 8, START, -1, cv2.LINE_AA)
    cv2.circle(vis, (goal[1], goal[0]), 8, GOAL, -1, cv2.LINE_AA)

    return vis


def visualize_path(map_img, path, start, goal, video_writer=None, show=True):
    # Building the final visualization frame
    vis = build_final_path_vis(map_img, path, start, goal)

    # Showing the final result in the same window
    if show:
        cv2.imshow("Dijkstra Live Exploration", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Holding final frame in the saved video for clarity
    if video_writer is not None:
        for _ in range(25):
            video_writer.write(vis)

    return vis


# -----------------------------
# Running Dijkstra search
# -----------------------------
def dijkstra_path_planning(map_img, start, goal, video_writer=None, live_frame_write=True, draw_every=75):
    # Initializing search structures
    height, width = map_img.shape
    pq = []
    cost_so_far = {start: 0}
    parent = {}

    heapq.heappush(pq, (0, start))
    explored_set = set()

    moves = [move_up, move_down, move_left, move_right]
    expansions = 0

    # Expanding nodes until goal is reached or queue is empty
    while pq:
        cost, node = heapq.heappop(pq)

        # Skipping already expanded nodes
        if node in explored_set:
            continue
        explored_set.add(node)

        # Stopping when goal is reached
        if node == goal:
            break

        for move in moves:
            nbr = move(node)

            # Skipping out-of-bounds neighbors
            if nbr[0] < 0 or nbr[0] >= height or nbr[1] < 0 or nbr[1] >= width:
                continue

            # Skipping obstacle cells
            if map_img[nbr] == 0:
                continue

            ne_cost = cost_compute(cost)
            if nbr not in cost_so_far or ne_cost < cost_so_far[nbr]:
                cost_so_far[nbr] = ne_cost
                parent[nbr] = node
                heapq.heappush(pq, (ne_cost, nbr))

        expansions += 1

        # Rendering exploration periodically to keep the video readable
        if live_frame_write and expansions % draw_every == 0:
            draw_live_exploration(
                map_img, explored_set, start, goal,
                video_writer=video_writer, write_frame=True
            )

    # Returning empty output when no path exists
    if goal != start and goal not in parent:
        return []

    # Reconstructing path from goal back to start
    path = [goal]
    cur = goal
    while cur != start:
        cur = parent[cur]
        path.append(cur)

    path.reverse()
    return path


# -----------------------------
# Main execution
# -----------------------------
if __name__ == "__main__":
    # Defining start and goal positions
    start_xy = (10, 10)
    goal_xy = (478, 487)

    start = (start_xy[1], start_xy[0])
    goal = (goal_xy[1], goal_xy[0])

    # Loading map and validating poses
    map_img = load_map_and_check_pose(start, goal, map_path=MAP_PATH)
    height, width = map_img.shape

    # Defining fixed output filenames and removing old outputs to guarantee overwriting
    video_filename = os.path.join(RESULTS_DIR, "dijkstra_exploration.mp4")
    path_nodes_filename = os.path.join(RESULTS_DIR, "dijkstra_path_nodes.txt")
    path_image_filename = os.path.join(RESULTS_DIR, "dijkstra_final_path.png")

    remove_if_exists(video_filename)
    remove_if_exists(path_nodes_filename)
    remove_if_exists(path_image_filename)

    fps = 15
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))

    # Running the planner
    path = dijkstra_path_planning(
        map_img, start, goal,
        video_writer=video_writer,
        live_frame_write=True,
        draw_every=75
    )

    # Saving outputs when a valid path is found
    if path:
        with open(path_nodes_filename, "w") as f:
            for node in path:
                f.write(f"{node}\n")

        final_vis = build_final_path_vis(map_img, path, start, goal)
        cv2.imwrite(path_image_filename, final_vis)

        visualize_path(map_img, path, start, goal, video_writer=video_writer, show=True)

    # Releasing video resources and saving final video
    video_writer.release()

    # Printing only file-saving confirmations
    print(f"Saved exploration video to: {video_filename}")
    print(f"Saved path nodes to: {path_nodes_filename}")
    print(f"Saved final path image to: {path_image_filename}")

    cv2.destroyAllWindows()
