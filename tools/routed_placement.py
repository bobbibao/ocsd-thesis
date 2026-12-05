"""SAM-aligned placement and internal proposal selection for a residual M5 slot."""
import math

import cv2
import numpy as np


def allowed_region(scene, slot, state):
    """Protect the masks and boxes of all matched slots other than the current target."""
    from ocsd.method import protect_regions
    dets, check = state
    matches = list(check['matched'])
    matches[slot] = (-1, 0.)
    masks = [obj.mask for obj in scene.objects]
    return protect_regions(np.ones_like(masks[slot], dtype=bool), masks, {'matched': matches}, dets)


def fit_donor(pixels, rgb, sam_mask, target_box, allowed):
    """Fit the SAM foreground to the box centre and composite under the protected mask.

    Alpha and premultiplied RGB use the same bilinear resampling, followed by a
    one-pixel-radius edge filter. Pixels outside the bounding box or allowed
    region are always retained exactly.
    """
    h, w = pixels.shape[:2]
    if (pixels.dtype != np.uint8 or pixels.shape != (h, w, 3) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or sam_mask.shape != rgb.shape[:2]
            or allowed.shape != (h, w) or allowed.dtype != np.bool_):
        raise ValueError('Expected RGB uint8 images and aligned masks')
    ys, xs = np.nonzero(sam_mask)
    x0, y0, x1, y1 = target_box
    left, top = max(0, math.floor(x0)), max(0, math.floor(y0))
    right, bottom = min(w, math.ceil(x1)), min(h, math.ceil(y1))
    if xs.size == 0 or right <= left or bottom <= top:
        return pixels.copy(), dict(changed_pixels=0, empty=True)
    src = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    a = sam_mask[src].astype(bool).astype(np.float32)
    rgba = np.dstack((rgb[src].astype(np.float32) * a[..., None], a))
    scale = min((right-left)/a.shape[1], (bottom-top)/a.shape[0])
    width = max(1, min(right-left, round(scale * a.shape[1])))
    height = max(1, min(bottom-top, round(scale * a.shape[0])))
    x, y = (right-left-width)//2, (bottom-top-height)//2
    patch = np.zeros((bottom-top, right-left, 4), np.float32)
    patch[y:y+height, x:x+width] = cv2.resize(rgba, (width, height), interpolation=cv2.INTER_LINEAR)
    patch = cv2.GaussianBlur(patch, (3, 3), .6, borderType=cv2.BORDER_CONSTANT)
    area = np.s_[top:bottom, left:right]
    blend = np.rint(patch[..., :3] + pixels[area] * (1 - patch[..., 3:4])).clip(0, 255).astype(np.uint8)
    out = pixels.copy()
    out[area] = np.where(allowed[area][..., None], blend, pixels[area])
    audit = dict(changed_pixels=int(np.any(out[area] != pixels[area], axis=2).sum()),
                 source_bbox=[int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
                 fit_box=[left+x, top+y, left+x+width, top+y+height],
                 visible_pixels=int(((patch[..., 3] > 0) & allowed[area]).sum()))
    return out, audit


def choose_refit(before_margin, candidate_records):
    """Filter on retention and improvement, then rank recovery before local margin.

    Caller supplies the original exemplar before the fresh one. Python's stable
    max selects the original exemplar on an exact tie. None keeps the current image.
    """
    if not math.isfinite(before_margin) or any(not math.isfinite(r['margin']) for r in candidate_records):
        raise ValueError('Non-finite internal CLIP margin')
    eligible = [r for r in candidate_records if r['changed_pixels'] > 0 and r['retained_all']
                and (r['target_matched'] or r['margin'] > before_margin)]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r['target_matched'], r['margin']))['donor']
