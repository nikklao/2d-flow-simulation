import matplotlib.pyplot as plt

import extract_curve
import load_image

def main():
  image_path = "images/airfoil.png"

  #this will load the image
  image = load_image(image_path)

  # this will extract the image
  curve = extract_curve(image)

  print("Number of boundary points:", len(curve))
  print("First five points:")
  print(curve[:5])

  if __name__ == "__main__":
    main()
