#!/usr/bin/env bash
# Downloads the three open-licensed textbook sources used as course material,
# pinned to the exact versions used in the project.
set -e
DEST=${1:-dataset/books}
mkdir -p "$DEST" && cd "$DEST"
fetch () {  # name url commit
  [ -d "$1" ] || git clone --filter=blob:none "$2" "$1"
  git -C "$1" checkout -q "$3"
}
fetch scikit-learn https://github.com/scikit-learn/scikit-learn.git f1a7d9c526c9aef06718ec2269e55a8e10ea5c95
fetch PythonDataScienceHandbook https://github.com/jakevdp/PythonDataScienceHandbook.git d66231454ef753818dc9213c9b5942e067266966
fetch d2l-en https://github.com/d2l-ai/d2l-en.git 23d7a5aecceee57d1292c56e90cce307f183bb0a
echo "Done. Now run: python -m src.build_corpus --books $DEST --out data"
