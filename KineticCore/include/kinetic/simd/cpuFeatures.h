/// cpuFeatures.h
#pragma once

namespace Kinetic::SIMD {
	/// <summary>
	/// Specifies available SIMD levels.
	/// </summary>
	enum class Level {
		Scalar,
		AVX2,
		NEON
	};

	/// <summary>
	/// Performs runtime detection of the best supported instruction-set level for the current CPU and returns the corresponding Level (e.g., AVX2, NEON, or Scalar).
	/// </summary>
	/// <returns>A Level enum value representing the best available implementation level for the current platform: Level::AVX2 when AVX2 is supported on x86_64, Level::NEON when NEON/ASIMD is available on ARM64, or Level::Scalar otherwise.</returns>
	Level DetectBestLevel();

	/// <summary>
	/// Returns the current effective Level. If a forced level is set in the global atomic g_ForcedLevel (not equal to kAutoDetect), that forced value is returned; otherwise DetectBestLevel() is called once to determine the best level and the result is cached for subsequent calls. This function is safe to call concurrently (atomic load and C++11 local static initialization are used).
	/// </summary>
	/// <returns>The effective Level: either the forced Level (from g_ForcedLevel) when it is not kAutoDetect, or the detected best Level (cached after the first detection).</returns>
	Level CurrentLevel();

	/// <summary>
	/// Sets the forced level by storing the provided Level value (as an int) into the global atomic g_ForcedLevel using relaxed memory ordering.
	/// </summary>
	/// <param name="level">The Level value to force; converted to an int and stored into the global g_ForcedLevel atomic.</param>
	void ForceLevel(Level level);

	/// <summary>
	/// Resets the global forced level to auto-detect by storing kAutoDetect into the atomic g_ForcedLevel with relaxed memory ordering.
	/// </summary>
	void ResetLevel();
}