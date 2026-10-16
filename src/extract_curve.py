import numpy as np
import matplotlib.pyplot as plt

from skimage import measure

def extract_curve(img_array):
    """
    Extract a closed, positively oriented curve from an image.
    :param img_array: m x n array containing B&W values for each pixel
    :type img_array: ndarray
    :returns curve: points defining the extracted curve
    :rtype curve: ndarray
    """
    # use skimage to find contours
    contours = measure.find_contour(img_array,fully_connected="low",positive_orientation="low")

    # choose contour corresponding to curve
    curve = []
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