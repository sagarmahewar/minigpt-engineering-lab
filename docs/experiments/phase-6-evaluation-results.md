# Phase 6 Evaluation Results

- Checkpoint: `/Users/sagarmahewar/Repos/minigpt-engineering-lab/checkpoints/phase4/best.pt`
- Tokenizer: `/Users/sagarmahewar/Repos/minigpt-engineering-lab/artifacts/tokenizers/bpe_4k/tokenizer.json`
- Device: `mps`

## Validation metrics

- Validation loss: 3.583562
- Validation perplexity (`exp(loss)`): 36.001534
- Validation tokens: 1076353
- Validation duration (s): 1.5689
- Validation tokens/sec: 686054.03

## Fixed-prompt generations

### Prompt: `Once upon a time, there was a little cat`
- Strategy: greedy
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Stopped on EOS: False
- Stop reason: max_new_tokens
- Distinct-1: 0.4000
- Distinct-2: 0.5949
- Repeated token ratio: 0.6000
- Max consecutive token run: 1
- Output:

` named Timmy. Timmy loved to play outside in the forest. One day, Timmy's mom told him to play with his mom. Timmy's mom said, "I am sorry, Timmy. Let's go to the park." Timmy said, "I'm sorry, Timmy. I'm sorry, Timmy. I'm sorry, Timmy. I'm sorry, Timmy. I'm sorry for you." Timmy`

### Prompt: `Once upon a time, there was a little cat`
- Strategy: sampling
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 100
- Stopped on EOS: False
- Stop reason: max_new_tokens
- Distinct-1: 0.6000
- Distinct-2: 0.9293
- Repeated token ratio: 0.4000
- Max consecutive token run: 1
- Output:

` named Max. Max wanted to play in the garden. One day, Max found a toy car around the garden, so he saw a big car. He saw that a big bear was a ball behind his car. Max was having so happy. He asked his favorite ball to be a great blanket with them. He didn't wait to take a butterfly. "I'm sorry, but we can be kind!" Max got to his tail. As they went to the wind came over to the big tree`

### Prompt: `A young boy went into the forest`
- Strategy: greedy
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Stopped on EOS: False
- Stop reason: max_new_tokens
- Distinct-1: 0.4125
- Distinct-2: 0.5823
- Repeated token ratio: 0.5875
- Max consecutive token run: 1
- Output:

`. He was very happy and he had a big box. He was very happy. He had a big box of the box. He was so happy. He wanted to play with his mom. He asked his mom if he could have a big box. He said, "I'm sorry, I'm sorry, I'm sorry to be careful. I'm sorry to be careful. I'm sorry`

### Prompt: `A young boy went into the forest`
- Strategy: sampling
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 100
- Stopped on EOS: False
- Stop reason: max_new_tokens
- Distinct-1: 0.4900
- Distinct-2: 0.7879
- Repeated token ratio: 0.5100
- Max consecutive token run: 1
- Output:

`. He was so excited! He was so excited to see the park, so he went to play. He heard a big hole in the woods. He stopped, so he was a blue hole. He noticed the boxs and he found a loud noise. But he was so excited! He looked like he heard a beautiful. He saw the kitchen. He was gone. John was going inside. He grabbed his friends and then he knew he wanted to play with it. Tommy put it. He`

### Prompt: `One sunny morning, a little girl discovered`
- Strategy: greedy
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Stopped on EOS: False
- Stop reason: max_new_tokens
- Distinct-1: 0.4500
- Distinct-2: 0.6329
- Repeated token ratio: 0.5500
- Max consecutive token run: 1
- Output:

` a little girl named Lily. She was very excited and she loved to play with her friends. One day, she saw a big tree with her friends. She wanted to play with her friends. She asked her friends, "I want to play with me. I have to play with you. She said, "I'm sorry, Lily. I'm sorry, Lily. I'm sorry, Lily`

### Prompt: `One sunny morning, a little girl discovered`
- Strategy: sampling
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 81
- Stopped on EOS: True
- Stop reason: eos_token
- Distinct-1: 0.5556
- Distinct-2: 0.8250
- Repeated token ratio: 0.4444
- Max consecutive token run: 1
- Output:

` a little girl who was very yummy. She loved to play outside in the park with her garden. She loved the park and she would put the park. The girl's eyes and play with her toy car in the car. The girl was very happy and she went very beautiful. She noticed something bad! The girl was very careful when she had lots of her dolls. It was a big,.`

### Prompt: `The rabbit was afraid of the dark because`
- Strategy: greedy
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Stopped on EOS: False
- Stop reason: max_new_tokens
- Distinct-1: 0.2375
- Distinct-2: 0.3544
- Repeated token ratio: 0.7625
- Max consecutive token run: 1
- Output:

` it was very happy. It was a big, and it was a big, and it was a big, and it was a little girl. She was so happy that she had a big, she had a big smile. She was so happy that she had a big, but it was very happy. She was so happy that she had a big, and she had a big smile. She was`

### Prompt: `The rabbit was afraid of the dark because`
- Strategy: sampling
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 100
- Stopped on EOS: False
- Stop reason: max_new_tokens
- Distinct-1: 0.5400
- Distinct-2: 0.8687
- Repeated token ratio: 0.4600
- Max consecutive token run: 1
- Output:

` it would be brave. One day, the little girl was going to the sky. She knew one was so she said it was flying in the sun. She ran to the kitchen and started to catch it. She jumped into the sun and it was the sun, "Don't eat this, I will be happy to be inside the other animals." The girl was so happy and the sun looked at the room. A bird felt a great, she was so happy. She said, "I'm`

## Aggregate quality metrics

- Average generated token count: 87.6250
- Average unique token ratio: 0.4607
- Average Distinct-1: 0.4607
- Average Distinct-2: 0.6969
- Average repeated token ratio: 0.5393
- Average repeated bigram ratio: 0.3031
- Average max consecutive token run: 1.0000

## Throughput benchmark

- Prompt: `Once upon a time, there was a little cat`
- Strategy: sampling
- Temperature: 0.8
- Top-k: 40
- Max new tokens: 100
- Warm-up tokens/sec: 292.6377
- Median tokens/sec over measured runs: 300.1776

Measured runs:
- Run 1: tokens=100, duration=0.3335s, tokens/sec=299.8590
- Run 2: tokens=100, duration=0.3327s, tokens/sec=300.5454
- Run 3: tokens=100, duration=0.3331s, tokens/sec=300.1776
- Run 4: tokens=100, duration=0.3332s, tokens/sec=300.0837
- Run 5: tokens=100, duration=0.3328s, tokens/sec=300.4621

## Note on run-to-run speed variation

- Throughput can vary across runs due to device scheduling, runtime caching effects, and other background workload on the machine.
