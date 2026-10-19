import numpy as np
from skimage import measure


def extract_curve(img_array):
    """
    Extract a curve from a grayscale image.

    Assumes the object has sufficient contrast against its
    background

    :param img_array: 2D grayscale image.
    :type img_array: numpy.ndarray
    :return: Array of (x, y) contour coordinates.
    :rtype: numpy.ndarray
    """

    # Check that the image is grayscale.
    if img_array.ndim != 2 or img_array.size == 0:
        raise ValueError("Expected a non-empty grayscale image.")

    if not np.isfinite(img_array).all():
        raise ValueError("Image contains invalid pixel values.")

    if np.ptp(img_array) == 0:
        raise ValueError("Image has no contrast.")

    # Find contours at the midpoint intensity.
    contours = measure.find_contours(
        img_array,
        level=0.5,
        fully_connected="low",
        positive_orientation="low"
    )

    # Check that a contour was found.
    if not contours:
        raise ValueError("No contours were found.")

    # Choose the longest contour.
    curve = max(contours, key=len).copy()

    # Convert from (row, column) to (x, y).
    # Flip the y-axis so it increases upward.
    curve[:, 1] = curve[:, 1]
    curve[:, 0] = img_array.shape[0] - curve[:, 0]

    curve = curve[:, [1, 0]]

    # Remove consecutive duplicate points.
    if len(curve) > 1:
        keep = np.ones(len(curve), dtype=bool)
        keep[1:] = np.any(
            np.diff(curve, axis=0) != 0,
            axis=1
        )
        curve = curve[keep]

    if len(curve) < 3:
        raise ValueError("Not enough contour points.")

    # Check whether the contour endpoints meet.
    endpoint_distance = np.linalg.norm(curve[0] - curve[-1])

    if endpoint_distance > 1.5:
        raise ValueError(
            "Contour is not closed. Check the input image."
        )

    # Close the contour explicitly if necessary.
    if endpoint_distance > 0:
        curve = np.vstack((curve, curve[0]))

    return curve


# # scikit image example
# # Construct some test data
# x, y = np.ogrid[-np.pi : np.pi : 100j, -np.pi : np.pi : 100j]
# r = np.sin(np.exp(np.sin(x) ** 3 + np.cos(y) ** 2))

# # Find contours at a constant value of 0.8
# contours = measure.find_contours(r, 0.8)

# # Display the image and plot all contours found
# fig, ax = plt.subplots()
# ax.imshow(r, cmap=plt.cm.gray)

# for contour in contours:
#     ax.plot(contour[:, 1], contour[:, 0], linewidth=2)

# ax.axis('image')
# ax.set_xticks([])
# ax.set_yticks([])
# plt.show()

# print(contours)
