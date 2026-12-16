"""k-means / GMM mode mining -- the PDS baseline.

Cluster each modality independently, match the two prototype sets by linear
assignment on their co-occurrence table, re-centroid every matched pair to the
mean of its agreement cell, and sort by cross-modal cosine similarity.

Kept intact so the baseline is the baseline's own code and not a paraphrase of it.  Reference:
Choi et al., "Multimodal Dataset Distillation Made Simple by Prototype-Guided
Data Synthesis", ICLR 2026.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

def resolve_cluster_methods(args):
    """Per-modality clustering methods, each falling back to args.cluster_method."""
    image_method = getattr(args, 'image_cluster_method', None) or args.cluster_method
    text_method = getattr(args, 'text_cluster_method', None) or args.cluster_method
    return image_method, text_method


def kmeans_tag(args):
    """Run tag for the k-means / GMM family: ``kmeans``, ``gmm``, ``gmmIMG-kmeansTXT``, ...

    The tag is what keeps the cached centroids, the synthetic images and the result
    files of different configurations from colliding, so it has to name every knob
    that changes the output and nothing else.

    """
    image_method, text_method = resolve_cluster_methods(args)
    tag = image_method if image_method == text_method else f'{image_method}IMG-{text_method}TXT'
    if getattr(args, 'cluster_seed', 42) != 42:
        tag += f'_cs{args.cluster_seed}'
    return tag


def fit_cluster(embeds, args, method=None):
    """Fit the configured clustering model on `embeds` and return (labels, centers).
    `method` overrides args.cluster_method (used by the mixed-modality pipeline)."""
    method = method or args.cluster_method
    # Distillation-level seed, separate from the downstream evaluation seeds.
    # Varying it exposes the variance of the distilled set itself.
    seed = getattr(args, 'cluster_seed', 42)
    if method == 'gmm':
        model = GaussianMixture(n_components=args.num_pairs, covariance_type='diag', random_state=seed)
        labels = model.fit_predict(embeds)
        centers = model.means_
    else:
        model = MiniBatchKMeans(n_clusters=args.num_pairs, random_state=seed, batch_size=10000, n_init=20)
        labels = model.fit_predict(embeds)
        centers = model.cluster_centers_
    return labels, centers


def cluster_embeddings(img_embeds, txt_embeds, args):
    """Mine PDS modes from the supplied rows without doing any artifact I/O.

    Caching belongs to ``cm2.engine.distill``, which knows the configured artifact root.
    Keeping a second hard-coded ``data/center`` cache here would let an isolated fresh run
    silently reuse modes from another run.
    """
    image_method, text_method = resolve_cluster_methods(args)

    if args.normalize_embedding:
        image_embeds_norm = normalize(img_embeds, axis=1)
        text_embeds_norm = normalize(txt_embeds, axis=1)

        img_labels, _ = fit_cluster(image_embeds_norm, args, method=image_method)
        txt_labels, _ = fit_cluster(text_embeds_norm, args, method=text_method)

        img_centers = np.zeros((args.num_pairs, image_embeds_norm.shape[1]), dtype=np.float32)
        txt_centers = np.zeros((args.num_pairs, text_embeds_norm.shape[1]), dtype=np.float32)

        for k in range(args.num_pairs):
            img_idx = np.where(img_labels == k)[0]
            txt_idx = np.where(txt_labels == k)[0]
            if len(img_idx) > 0:
                img_centers[k] = img_embeds[img_idx].mean(axis=0)
            if len(txt_idx) > 0:
                txt_centers[k] = txt_embeds[txt_idx].mean(axis=0)
    else:
        img_labels, img_centers = fit_cluster(img_embeds, args, method=image_method)
        txt_labels, txt_centers = fit_cluster(txt_embeds, args, method=text_method)

    df = pd.DataFrame({
        'index': np.arange(len(img_labels)),
        'img_cluster': img_labels,
        'txt_cluster': txt_labels,
    })
    count_table = df.groupby(['img_cluster', 'txt_cluster']).size().unstack(fill_value=0)
    cost_matrix = -count_table.values
    img_idxs, txt_idxs = linear_sum_assignment(cost_matrix)

    return match_and_sort_centers(
        img_labels, txt_labels, img_idxs, txt_idxs,
        img_centers, txt_centers, img_embeds, txt_embeds, args)


def match_and_sort_centers(img_labels, txt_labels, img_idxs, txt_idxs, img_centers, txt_centers, img_embeds, txt_embeds, args):


    matched_img_centers = []
    matched_txt_centers = []

    for i, j in zip(img_idxs, txt_idxs):
        mask = (img_labels == i) & (txt_labels == j)
        num_matched = np.sum(mask)
        print(f"Matched Image cluster {i} with Text cluster {j} -> {num_matched} samples")

        if num_matched == 0 and args.num_pairs < 300:
            matched_img_centers.append(img_centers[i])
            matched_txt_centers.append(txt_centers[j])
        elif num_matched == 0:
            print(f"Warning: No samples matched for Image cluster {i} and Text cluster {j}. Using original centers.")
            matched_img_centers.append(img_centers[i])
            matched_txt_centers.append(txt_centers[j])
        else:
            matched_img_centers.append(img_embeds[mask].mean(axis=0))
            matched_txt_centers.append(txt_embeds[mask].mean(axis=0))

    matched_img_centers = np.stack(matched_img_centers, axis=0)
    matched_txt_centers = np.stack(matched_txt_centers, axis=0)

    norm_img = matched_img_centers / np.linalg.norm(matched_img_centers, axis=1, keepdims=True)
    norm_txt = matched_txt_centers / np.linalg.norm(matched_txt_centers, axis=1, keepdims=True)
    sims_np = np.sum(norm_img * norm_txt, axis=1)
    sorted_indices = np.argsort(sims_np)[::-1]

    return matched_img_centers[sorted_indices], matched_txt_centers[sorted_indices]


