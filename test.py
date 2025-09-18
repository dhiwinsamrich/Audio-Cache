import os
import google.generativeai as genai
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(dotenv_path='config/.env')

# Fetch the API key from environment variables
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL_ID = "gemini-2.5-flash-image-preview"

# Check if the Gemini API Key is provided
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables.")



# Configure the Gemini API
genai.configure(api_key=GOOGLE_API_KEY)

# Initialize the Gemini client
client = genai.GenerativeModel(model_name=MODEL_ID)

def enhance_prompt(user_prompt):
    """
    Enhance a user prompt for image generation using Gemini.
    
    Args:
        user_prompt (str): The original user prompt
        
    Returns:
        str: Enhanced prompt for image generation
    """
    # Define a system prompt for fine-tuning
    system_prompt = "You are an AI assistant that enhances user prompts for image generation. Elaborate on the user's prompt to make it more descriptive and suitable for generating a detailed image. Focus on visual details, style, and composition."

    # Combine system prompt and user prompt for fine-tuning
    fine_tuning_prompt = f"System: {system_prompt}\nUser: {user_prompt}\nEnhanced Prompt: "

    print(f"Enhancing prompt for image generation: {user_prompt}")

    # Fine-tune the user prompt with Gemini
    fine_tuned_response = client.generate_content(fine_tuning_prompt)

    # Extract the fine-tuned prompt
    if fine_tuned_response.candidates and fine_tuned_response.candidates[0].content.parts:
        enhanced_prompt = fine_tuned_response.candidates[0].content.parts[0].text
        print(f"Enhanced prompt: {enhanced_prompt}")
        return enhanced_prompt
    else:
        print("Could not enhance the prompt. Using original user prompt.")
        return user_prompt


def generate_image(prompt, save_path=None, existing_image_path=None):
    """
    Generate an image based on the given prompt using Gemini.
    
    Args:
        prompt (str): The prompt for image generation
        save_path (str, optional): Path to save the generated image
        
    Returns:
        tuple: (success_flag, image_path or error_message)
    """
    try:
        print(f"Generating image with prompt: {prompt}")
        
        # Prepare content for Gemini
        content = [prompt]
        if existing_image_path:
            try:
                img = Image.open(existing_image_path)
                content.append(img)
                print(f"Loaded existing image from {existing_image_path}")
            except FileNotFoundError:
                print(f"Existing image not found at {existing_image_path}. Generating new image.")
            except Exception as e:
                print(f"Error loading existing image: {e}. Generating new image.")

        # Generate an image
        response = client.generate_content(content)

        # Try to extract image binary data
        image_parts = [
            part.inline_data.data
            for part in response.candidates[0].content.parts
            if hasattr(part, "inline_data") and part.inline_data and hasattr(part.inline_data, "data")
        ]

        print(f"Extracted {len(image_parts)} image parts from the response.")

        # Save the first image if any were generated
        if image_parts:
            image_data = image_parts[0]
            image = Image.open(BytesIO(image_data))
            
            # Save the image if a path was provided
            if save_path:
                image.save(save_path)
                print(f"Image saved to {save_path}")
                return True, save_path
            else:
                # Return the image data if no save path
                return True, image_data
        else:
            print("No image parts found in the response.")
            if response.candidates and response.candidates[0].content.parts:
                for part in response.candidates[0].content.parts:
                    if hasattr(part, "text"):
                        print(f"Part text: {part.text}")
                    if hasattr(part, "inline_data"):
                        print(f"Part inline_data: {part.inline_data}")
            print(f"Full response object: {response}")
            return False, "No image generated"
    except Exception as e:
        print(f"Error generating image: {str(e)}")
        return False, str(e)


def generate_instagram_image(topic, save_path=None, existing_image_path=None):
    """
    Generate an Instagram-ready image based on a topic.
    
    Args:
        topic (str): The topic for the Instagram post
        save_path (str, optional): Path to save the generated image
        
    Returns:
        tuple: (success_flag, image_path or error_message)
    """
    # Create a prompt specifically for Instagram-style images
    base_prompt = f"Create a beautiful, high-quality photo about {topic}. The image should be visually appealing with good composition, lighting, and colors that would perform well on keeping the user engaged."
    
    # Enhance the prompt
    enhanced_prompt = enhance_prompt(base_prompt)
    
    # Generate the image
    return generate_image(enhanced_prompt, save_path, existing_image_path)


# Example usage
if __name__ == "__main__":
    # Get user input for the prompt
    user_prompt = input("Enter your prompt for image generation: ")
    
    # Enhance the prompt
    enhanced_prompt = enhance_prompt(user_prompt)
    
    # Generate and save the image
    success, result = generate_image(enhanced_prompt, f"image_1.png")
    
    if success:
        print(f"Image successfully generated and saved to {result}")
    else:
        print(f"Failed to generate image: {result}")