/// broadcast.cpp
#include <algorithm>
#include <stdexcept>
#include <kinetic/operations/broadcast/broadcast.h>

namespace Kinetic {
	static size_t GetAlignedDim(const Utils::Shape& shape, size_t i, size_t offset) {
		return (i < offset) ? 1 : shape[i - offset];
	}

	BroadcastInfo ComputeBroadcast(const Utils::Shape& shapeA, const std::vector<size_t>& stridesA,
		const Utils::Shape& shapeB, const std::vector<size_t>& stridesB) {
		BroadcastInfo info;

		const size_t rankA = shapeA.Rank();
		const size_t rankB = shapeB.Rank();
		const size_t rank = std::max(rankA, rankB);

		info.strideA.resize(rank);
		info.strideB.resize(rank);

		std::vector<size_t> resultDims(rank);

		const size_t offsetA = rank - rankA;
		const size_t offsetB = rank - rankB;

		for (size_t i = 0; i < rank; ++i) {
			size_t dimA = GetAlignedDim(shapeA, i, offsetA);
			size_t dimB = GetAlignedDim(shapeB, i, offsetB);

			if (dimA != dimB && dimA != 1 && dimB != 1) {
				throw std::runtime_error("ERROR: Broadcast mismatch between shapes");
			}

			resultDims[i] = std::max(dimA, dimB);

			info.strideA[i] = (i < offsetA || dimA == 1) ? 0 : stridesA[i - offsetA];
			info.strideB[i] = (i < offsetB || dimB == 1) ? 0 : stridesB[i - offsetB];
		}

		info.shape = Utils::Shape{ resultDims };

		return info;
	}

	BroadcastInfo ComputeBroadcastTo(const Utils::Shape& sourceShape, const std::vector<size_t>& sourceStrides, const Utils::Shape& targetShape) {
		BroadcastInfo info;

		const size_t sourceRank = sourceShape.Rank();
		const size_t targetRank = targetShape.Rank();

		if (sourceRank > targetRank) {
			throw std::runtime_error("ERROR: Cannot broadcast to smaller shape");
		}

		const size_t offset = targetRank - sourceRank;

		info.shape = targetShape;
		info.strideA.resize(targetRank);

		for (size_t i = 0; i < targetRank; ++i) {
			size_t sourceDim = GetAlignedDim(sourceShape, i, offset);
			size_t targetDim = targetShape[i];

			if (sourceDim != targetDim && sourceDim != 1) {
				throw std::runtime_error("ComputeBroadcastTo: incompatible shapes");
			}

			info.strideA[i] = (i < offset || sourceDim == 1) ? 0 : sourceStrides[i - offset];
		}

		return info;
	}

	bool CanBroadcast(const Utils::Shape& shapeA, const Utils::Shape& shapeB) {
		const size_t rankA = shapeA.Rank();
		const size_t rankB = shapeB.Rank();
		const size_t rank = std::max(rankA, rankB);

		const size_t offsetA = rank - rankA;
		const size_t offsetB = rank - rankB;

		for (size_t i = 0; i < rank; ++i) {
			size_t dimA = GetAlignedDim(shapeA, i, offsetA);
			size_t dimB = GetAlignedDim(shapeB, i, offsetB);

			if (dimA != dimB && dimA != 1 && dimB != 1) {
				return false;
			}
		}

		return true;
	}
}