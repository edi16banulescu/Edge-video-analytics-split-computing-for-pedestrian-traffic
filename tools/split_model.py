#!/usr/bin/env python3
"""
Split SSD MobileNet V1 COCO into:
  - head.tflite              → Android device  (image_tensor → feature map)
  - frozen_inference_graph.pb → server          (feature map  → detections)

The server feeds the received feature map directly to the split tensor,
skipping the head computation entirely.

Usage:
    cd tools/
    pip install -r requirements.txt
    python split_model.py

Outputs:
    head.tflite                        copy → app/src/main/assets/models/
    ssd_mobilenet_v1_coco_2018_01_28/
      frozen_inference_graph.pb        copy → server_stub/
"""

import os
import sys
import urllib.request
import tarfile
import numpy as np

import tensorflow.compat.v1 as tf
from tensorflow.python.framework import graph_util
tf.disable_v2_behavior()

# ── Configuration ─────────────────────────────────────────────────────────────

DOWNLOAD_URL = (
    "http://download.tensorflow.org/models/object_detection/"
    "ssd_mobilenet_v1_coco_2018_01_28.tar.gz"
)
ARCHIVE_NAME  = "ssd_mobilenet_v1_coco.tar.gz"
MODEL_DIR     = "ssd_mobilenet_v1_coco_2018_01_28"
FROZEN_GRAPH  = os.path.join(MODEL_DIR, "frozen_inference_graph.pb")

# Split after the 11th depthwise-separable block of MobileNet V1.
# Output shape: [1, 19, 19, 512] = ~723 KB as float32.
# Chosen because it is well-studied in the split-computing literature and
# leaves a small enough tail for the server to run quickly.
SPLIT_LAYER   = "FeatureExtractor/MobilenetV1/MobilenetV1/Conv2d_11_pointwise/Relu6"
INPUT_NODE    = "image_tensor"
INPUT_SHAPE   = {"image_tensor": [1, 300, 300, 3]}

OUTPUT_NODES  = [
    "detection_boxes",
    "detection_scores",
    "detection_classes",
    "num_detections",
]

HEAD_TFLITE   = "head.tflite"

# ── Step 1 – Download ─────────────────────────────────────────────────────────

def download_model():
    if os.path.isfile(FROZEN_GRAPH):
        print(f"[skip] {FROZEN_GRAPH} already present")
        return
    print("Downloading SSD MobileNet V1 COCO (~180 MB)…")
    def _progress(block, block_size, total):
        done = block * block_size
        if total > 0:
            pct = min(done * 100 // total, 100)
            print(f"\r  {pct}%", end="", flush=True)
    urllib.request.urlretrieve(DOWNLOAD_URL, ARCHIVE_NAME, reporthook=_progress)
    print()
    print("Extracting…")
    with tarfile.open(ARCHIVE_NAME) as tar:
        tar.extractall(".")
    print(f"Extracted → {MODEL_DIR}/")

# ── Step 2 – Export head as TFLite ────────────────────────────────────────────

# Name of the placeholder we inject to replace the TF1 preprocessor.
# The Android app will normalize pixels to [-1, 1] before feeding this model.
FLOAT_INPUT = "float_input"

def _build_head_graph(full_graph_def):
    """
    The frozen graph's Preprocessor uses TensorArray ops that TFLite can't
    convert. We replace the entire preprocessor with a direct float32
    placeholder, then extract the subgraph up to the split layer.
    """
    from tensorflow.core.framework.attr_value_pb2 import AttrValue
    from tensorflow.core.framework.tensor_shape_pb2 import TensorShapeProto

    # Load graph to inspect op connectivity
    with tf.Graph().as_default() as g:
        tf.import_graph_def(full_graph_def, name="")

    # Find the first Conv2D op inside the FeatureExtractor scope dynamically
    # (the exact name varies slightly between model versions)
    conv0 = None
    for op in g.get_operations():
        if "Conv2d_0" in op.name and "FeatureExtractor" in op.name and op.type == "Conv2D":
            conv0 = op
            break
    if conv0 is None:
        raise RuntimeError(
            "Could not find Conv2d_0 in FeatureExtractor. "
            "Available FeatureExtractor ops:\n" +
            "\n".join(op.name for op in g.get_operations() if "FeatureExtractor" in op.name)[:2000]
        )
    preprocessor_output_node = conv0.inputs[0].name.split(":")[0]
    print(f"  Preprocessor output node : {preprocessor_output_node}")

    # Collect all ancestor nodes of the preprocessor output (nodes to remove)
    node_map = {n.name: n for n in full_graph_def.node}

    def ancestors(start_name):
        visited, stack = set(), [start_name]
        while stack:
            name = stack.pop()
            if name in visited:
                continue
            visited.add(name)
            node = node_map.get(name)
            if node:
                for inp in node.input:
                    stack.append(inp.lstrip("^").split(":")[0])
        return visited

    nodes_to_remove = ancestors(preprocessor_output_node)
    print(f"  Removing {len(nodes_to_remove)} preprocessor/input nodes")

    # Build a new GraphDef: float placeholder + all non-preprocessor nodes
    new_graph = tf.GraphDef()

    ph = new_graph.node.add()
    ph.name = FLOAT_INPUT
    ph.op = "Placeholder"
    ph.attr["dtype"].type = 1  # DT_FLOAT
    sp = TensorShapeProto()
    for s in [1, 300, 300, 3]:
        sp.dim.add().size = s
    ph.attr["shape"].CopyFrom(AttrValue(shape=sp))

    for node in full_graph_def.node:
        if node.name in nodes_to_remove:
            continue
        nn = new_graph.node.add()
        nn.CopyFrom(node)
        for i, inp in enumerate(list(nn.input)):
            inp_node = inp.lstrip("^").split(":")[0]
            if inp_node in nodes_to_remove:
                nn.input[i] = FLOAT_INPUT

    # Extract only the ops needed to reach the split layer
    return graph_util.extract_sub_graph(new_graph, dest_nodes=[SPLIT_LAYER])


def export_head():
    print(f"\n[head] {FLOAT_INPUT} (float32 [-1,1]) → {SPLIT_LAYER}")

    full_graph_def = tf.GraphDef()
    with open(FROZEN_GRAPH, "rb") as f:
        full_graph_def.ParseFromString(f.read())

    head_graph = _build_head_graph(full_graph_def)

    head_pb = "head_subgraph.pb"
    with open(head_pb, "wb") as f:
        f.write(head_graph.SerializeToString())

    converter = tf.lite.TFLiteConverter.from_frozen_graph(
        graph_def_file=head_pb,
        input_arrays=[FLOAT_INPUT],
        output_arrays=[SPLIT_LAYER],
        input_shapes={FLOAT_INPUT: [1, 300, 300, 3]},
    )
    tflite_model = converter.convert()

    with open(HEAD_TFLITE, "wb") as f:
        f.write(tflite_model)

    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    payload_kb = int(np.prod(out["shape"])) * 4 / 1024

    print(f"  Input  : {inp['shape'].tolist()}  {inp['dtype'].__name__}  (normalize: pixel/127.5 - 1.0)")
    print(f"  Output : {out['shape'].tolist()}  {out['dtype'].__name__}")
    print(f"  Payload: {payload_kb:.1f} KB per frame (float32, uncompressed)")
    print(f"  Saved  → {HEAD_TFLITE}")

# ── Step 3 – Verify tail runs on the server side ──────────────────────────────

def verify_tail():
    """
    Feed dummy tensors to both image_tensor and the split layer.
    TF's feed_dict overrides the split layer's computed value, so the head
    computation is bypassed while the postprocessor's side-inputs (TensorArray
    size etc.) are still satisfied via image_tensor.
    """
    print(f"\n[tail] verifying server can feed split tensor directly...")
    graph_def = tf.GraphDef()
    with open(FROZEN_GRAPH, "rb") as f:
        graph_def.ParseFromString(f.read())

    with tf.Graph().as_default():
        tf.import_graph_def(graph_def, name="")
        with tf.Session() as sess:
            image_t  = sess.graph.get_tensor_by_name("image_tensor:0")
            split_t  = sess.graph.get_tensor_by_name(f"{SPLIT_LAYER}:0")
            out_ts   = [sess.graph.get_tensor_by_name(f"{n}:0") for n in OUTPUT_NODES]
            dummy_img   = np.zeros([1, 300, 300, 3], dtype=np.uint8)
            dummy_split = np.zeros([1, 19, 19, 512], dtype=np.float32)
            results = sess.run(out_ts, feed_dict={
                image_t:  dummy_img,
                split_t:  dummy_split,
            })

    for name, val in zip(OUTPUT_NODES, results):
        print(f"  {name:22s}: {val.shape}")
    print("  Tail OK")

# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary():
    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║  Done – next steps                                               ║
╠══════════════════════════════════════════════════════════════════╣
║  Android (head)                                                  ║
║    cp head.tflite                                                ║
║       app/src/main/assets/models/head.tflite                     ║
║                                                                  ║
║  Server (tail)                                                   ║
║    cp {FROZEN_GRAPH}                                             ║
║       server_stub/frozen_inference_graph.pb                      ║
║                                                                  ║
║  Split tensor : {SPLIT_LAYER + ":0"}   ║
║  Payload      : ~723 KB / frame (float32)                        ║
╚══════════════════════════════════════════════════════════════════╝
""")

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    download_model()
    export_head()
    verify_tail()
    print_summary()
