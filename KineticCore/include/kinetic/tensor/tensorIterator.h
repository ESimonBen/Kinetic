/// tensorIterator.h
#pragma once
#include <iterator>
#include <kinetic/tensor/tensorElement.h>

namespace Kinetic::TensorCore {
	class Tensor;

	/// <summary>
	/// A forward iterator for traversing a Tensor's elements. The iterator provides either const or mutable access depending on the template parameter.
	/// </summary>
	/// <typeparam name="isConst">If true, the iterator provides const access (uses const Tensor and yields const element references). If false, it provides mutable access.</typeparam>
	template <bool isConst>
	class TensorIterator {
	private:
		using TensorType = std::conditional_t<isConst, const Tensor, Tensor>; /// Type alias that selects either const Tensor or Tensor based on a compile-time boolean.

		TensorType* m_Tensor; /// Pointer to a TensorType object.
		size_t m_Index; /// Index within the tensor.

	public:
		using iteratorCategory = std::forward_iterator_tag; /// Makes TensorIterator a forward iterator.
		using differenceType = std::ptrdiff_t; /// Makes the type of he difference of 2 TensorIterators the same as that of 2 pointers.
		using valueType = Utils::Scalar; /// Makes the type of the value Scalar
		using reference = TensorElement<isConst>; /// Makes the type of the reference returned TensorElement

		/// <summary>
		/// Constructs a TensorIterator that refers to the given tensor at the specified index.
		/// </summary>
		/// <param name="tensor">Pointer to the tensor to iterate over.</param>
		/// <param name="index">The index within the tensor that the iterator should refer to.</param>
		TensorIterator(TensorType* tensor, size_t index)
			: m_Tensor(tensor), m_Index(index)
		{}

		/// <summary>
		/// Dereferences the iterator to obtain a reference to the current tensor element.
		/// </summary>
		/// <returns>A reference (of the iterator's reference type) to the element at the current index, obtained via m_Tensor->At(m_Index). The method is const and does not modify the iterator.</returns>
		reference operator*() const {
			return m_Tensor->At(m_Index);
		}

		/// <summary>
		/// Prefix increment operator that advances the iterator to the next position by incrementing its internal index.
		/// </summary>
		/// <returns>A reference to the incremented iterator (modified *this).</returns>
		TensorIterator& operator++() {
			++m_Index;
			return *this;
		}

		/// <summary>
		/// Postfix increment operator that advances the iterator to the next position by incrementing its internal index.
		/// </summary>
		/// <param name=""></param>
		/// <returns></returns>
		TensorIterator operator++(int) {
			TensorIterator temp = *this;
			++*this;
			return temp;
		}
		
		/// <summary>
		/// Determines whether this TensorIterator is equal to another.
		/// </summary>
		/// <param name="other">The iterator to compare against; equality is true when both iterators refer to the same tensor and have the same index.</param>
		/// <returns>true if both iterators refer to the same tensor and have the same index; otherwise false.</returns>
		bool operator==(const TensorIterator& other) const {
			return m_Tensor == other.m_Tensor && m_Index == other.m_Index;
		}
		
		/// <summary>
		/// Checks whether this TensorIterator is not equal to another.
		/// </summary>
		/// <param name="other">The TensorIterator to compare with this iterator.</param>
		/// <returns>true if the two iterators are not equal; otherwise false.</returns>
		bool operator!=(const TensorIterator& other) const {
			return !(*this == other);
		}
	};
}