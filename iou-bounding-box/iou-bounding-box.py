def iou(box_a: list, box_b: list) -> float:
    """
    Returns IoU as a float.
    """
    x1_a, y1_a, x2_a, y2_a = box_a
    x1_b, y1_b, x2_b, y2_b = box_b 
    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)

    intersection = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    area1 = (x2_a - x1_a) * (y2_a - y1_a)
    area2 = (x2_b - x1_b) * (y2_b - y1_b)
    union = area1 + area2 - intersection

    return intersection / union