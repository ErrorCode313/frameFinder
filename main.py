import os
import sys
import time
from multiprocessing import Process, Queue, Event

import cv2
import numpy as np
import yt_dlp


def format_time(seconds: float) -> str:
    """Helper function to format seconds into hh:mm:ss"""
    return time.strftime("%H:%M:%S", time.gmtime(seconds))


def search_worker(
    worker_id: int, 
    url: str, 
    target_gray: np.ndarray, 
    start_time: float, 
    end_time: float, 
    result_queue: Queue,
    stop_event: Event
) -> None:
    
    print(f"Worker {worker_id}: {format_time(start_time)} -> {format_time(end_time)}")

    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
    current_time = start_time

    target_resized = False
    local_frame_count = 0

    best_score = -1.0
    best_time = 0.0

    while current_time < end_time and not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        local_frame_count += 1
        current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000

        # Fast scan: check every 3rd frame
        if local_frame_count % 3 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if not target_resized:
                target_gray = cv2.resize(target_gray, (gray.shape[1], gray.shape[0]))
                target_resized = True

            if np.std(gray) < 5.0:
                continue

            res = cv2.matchTemplate(gray, target_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)

            if max_val > best_score:
                best_score = max_val
                best_time = current_time

            # BULLETPROOF EARLY EXIT
            if best_score >= 0.98:
                print(f"\n[!] Worker {worker_id} found a near-perfect match ({best_score:.2f})! Triggering early exit...")
                stop_event.set()
                break

            if local_frame_count % 900 == 0:
                print(f"[Worker {worker_id}] Scanning at {format_time(current_time)}... (Local Best: {best_score:.2f})")

    cap.release()
    print(f"Worker {worker_id} complete. Max score: {best_score:.2f} at {format_time(best_time)}")
    result_queue.put((best_score, best_time))


def fast_find(youtube_url: str, target_path: str, num_workers: int = 4) -> tuple:
    print(f"Extracting metadata for: {youtube_url}")
    
    # 'noplaylist: True' ensures you don't waste 10 seconds downloading metadata for an entire playlist
    ydl_opts = {"format": "best", "quiet": True, "noplaylist": True}
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        url = info["url"]
        duration = info["duration"]

    print(f"Video Duration: {format_time(duration)}. Spawning {num_workers} fast workers...")

    # Load in grayscale (0) for speed
    target_img = cv2.imread(target_path, 0)
    if target_img is None:
        raise FileNotFoundError(f"Target image missing or unreadable at: '{target_path}'")

    result_queue = Queue()
    stop_event = Event()
    chunk_size = duration / num_workers
    processes = []

    for i in range(num_workers):
        start = i * chunk_size
        end = (i + 1) * chunk_size
        p = Process(
            target=search_worker,
            args=(i + 1, url, target_img, start, end, result_queue, stop_event),
        )
        processes.append(p)
        p.start()

    results = [result_queue.get() for _ in range(num_workers)]

    for p in processes:
        p.join()

    global_best_score = -1.0
    global_best_time = 0.0

    for score, t_stamp in results:
        if score > global_best_score:
            global_best_score = score
            global_best_time = t_stamp

    return global_best_score, global_best_time


if __name__ == "__main__":
    # Ensure minimum required arguments are passed
    if len(sys.argv) < 3:
        print("Usage: python main.py <youtube_url> <image_path> [worker_count]")
        print("Example: python main.py https://youtu.be/xyz frame.jpg 6")
        sys.exit(1)

    TARGET_VIDEO = sys.argv[1]
    TARGET_IMAGE = sys.argv[2]
    
    # Make worker count optional, default to 4, and handle typos safely
    # try:
    #     WORKER_COUNT = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    # except ValueError:
    #     print("Warning: Worker count must be an integer. Defaulting to 4.")
    #     WORKER_COUNT = 4

    MIN_SCORE = 0.60

    # print(f"=== Starting Fast Video Frame Search ({WORKER_COUNT} workers) ===")
    start_time = time.time()

    try:
        best_score, best_time = fast_find(TARGET_VIDEO, TARGET_IMAGE, num_workers=4)

        print("\n=== Search Results ===")
        if best_score > MIN_SCORE:
            print(f"SUCCESS: Match located at {format_time(best_time)}")
            print(f"Confidence Score: {best_score:.2f}")
        else:
            print(f"FAILED: No meaningful match found. (Peak score: {best_score:.2f})")

    except Exception as e:
        print(f"\nError: {e}")

    print(f"\nTotal processing time: {time.time() - start_time:.2f} seconds.")