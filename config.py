# config.py

IMG_SIZE = 320
PATCH_SIZE = 20
EMBED_DIM = 256      # ViT hidden dim
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2
K_NEIGHBORS = 8      # for graph adjacency

# Pretrain
PRETRAIN_EPOCHS = 5   # set to 800 to match paper (requires big compute)
PRETRAIN_LR = 5e-4
BATCH_SIZE = 16

# Classifier
GCN_HIDDEN = 256
TRANSFORMER_DEPTH = 3
TRANSFORMER_HEADS = 8
TRANSFORMER_MLP = 512
NUM_CLASSES = 2       # real/fake
