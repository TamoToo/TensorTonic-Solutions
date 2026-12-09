def iou(box_a: list, box_b: list) -> float:
    """
    Returns IoU as a float.
    """
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    intersection = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    area1 = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area2 = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area1 + area2 - intersection

    return intersection / union