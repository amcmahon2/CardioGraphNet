from PIL import Image

def loadImage(filePath):
    try:
        image = Image.open(filePath)
        image.show()  # Display the image
        return image  # Return the image object for preprocessing later
    except Exception as e:
        print(f"Error loading image: {e}")
        return None
    
def preprocess(image):
    print(f"Successfully loaded! {image}")

def main():
    img = loadImage("/Users/pranava/Documents/S25/5740/CardioGraphNet/dataset/test/ECG_Images_of_Myocardial_Infarction_Patients/test (7).jpg")
    if img:
        # Heartbeats are generally higher for females, than males
        preprocess(img)

if __name__ == "__main__":
    main()