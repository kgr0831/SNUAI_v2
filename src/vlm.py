import torch
import ast
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

def load_model(model_name, quantize=False):
    """
    Loads the Qwen-VL model and processor.
    Returns (model, processor).
    """
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    
    # Normally we would use bitsandbytes for quantization if quantize=True.
    # For now we use the baseline approach of loading in float16 directly.
    # Since Qwen3-VL is similar to Qwen2-VL, we'll use Qwen2VLForConditionalGeneration
    # if transformers hasn't added Qwen3VLForConditionalGeneration yet.
    # We can try AutoModelForCausalLM if it fails, but sticking to baseline for now.
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor

def parse_listwise_output(output_text):
    """
    Parses output of the form [1, 2, 3, 4] from the model text.
    Returns the parsed list if valid, else returns None.
    """
    try:
        start_idx = output_text.find('[')
        end_idx = output_text.rfind(']')
        if start_idx != -1 and end_idx != -1:
            list_str = output_text[start_idx : end_idx+1]
            result = ast.literal_eval(list_str)
            if isinstance(result, list) and len(result) == 4 and sorted(result) == [1, 2, 3, 4]:
                return result
    except:
        pass
    return None

def order_listwise(model, processor, images, sentence, do_sample=False, temperature=0.7):
    """
    Runs the listwise prompt for 4 images.
    Implements a CoT prompt: describe each frame, then order.
    `images` is a list of 4 file paths.
    """
    content = []
    for i, img_path in enumerate(images):
        content.append({
            "type": "image",
            "image": img_path,
        })
        content.append({"type": "text", "text": f"\nImage {i+1}\n"})

    user_text = (
        f"Thinking about the sentence: \"{sentence}\"\n"
        "Look at the 4 images above labeled Image 1 to Image 4.\n"
        "First, briefly describe the key action or state in each image.\n"
        "Then, determine the correct chronological order of these images to match the sentence. "
        "Provide your final answer ONLY as a Python list of integers at the very end.\n"
        "Example: [1, 2, 3, 4]"
    )
    content.append({"type": "text", "text": user_text})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    # To handle generation without sampling args if do_sample=False
    gen_kwargs = {"max_new_tokens": 512, "do_sample": do_sample}
    if do_sample:
        gen_kwargs["temperature"] = temperature
        
    with torch.no_grad():
        generated_ids = model.generate(**inputs, **gen_kwargs)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    parsed = parse_listwise_output(output_text)
    return parsed, output_text

def compare_pair(model, processor, img_a_path, img_b_path, sentence, do_sample=False, temperature=0.7):
    """
    Compares two images to determine which comes first based on the sentence.
    Returns 1 if img_a comes first, 2 if img_b comes first, or None on parse failure.
    """
    content = [
        {"type": "image", "image": img_a_path},
        {"type": "text", "text": "\nImage 1\n"},
        {"type": "image", "image": img_b_path},
        {"type": "text", "text": "\nImage 2\n"}
    ]
    
    user_text = (
        f"Thinking about the sentence: \"{sentence}\"\n"
        "Look at the 2 images above labeled Image 1 and Image 2. "
        "Which image comes first chronologically according to the sentence?\n"
        "Reply ONLY with the number '1' or '2'."
    )
    content.append({"type": "text", "text": user_text})
    
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    gen_kwargs = {"max_new_tokens": 16, "do_sample": do_sample}
    if do_sample:
        gen_kwargs["temperature"] = temperature
        
    with torch.no_grad():
        generated_ids = model.generate(**inputs, **gen_kwargs)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    if "1" in output_text and "2" not in output_text:
        return 1
    elif "2" in output_text and "1" not in output_text:
        return 2
    # Simple fallback: if '1' appears before '2'
    idx1 = output_text.find("1")
    idx2 = output_text.find("2")
    if idx1 != -1 and idx2 != -1:
        return 1 if idx1 < idx2 else 2
    elif idx1 != -1:
        return 1
    elif idx2 != -1:
        return 2
    
    return None
