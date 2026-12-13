# Phase 5 Generation Results

Source JSON: `docs/experiments/phase-5-generation-results.json`

- Checkpoint: `/Users/sagarmahewar/Repos/minigpt-engineering-lab/checkpoints/phase4/best.pt`
- Tokenizer: `/Users/sagarmahewar/Repos/minigpt-engineering-lab/artifacts/tokenizers/bpe_4k/tokenizer.json`
- Device: `mps`

## Prompt 1

Prompt: `Once upon a time, there was a little cat`

### Greedy (max_new_tokens=80)
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Duration: 0.3955s
- Tokens/sec: 202.2931
- Output:

` named Timmy. Timmy loved to play outside in the forest. One day, Timmy's mom told him to play with his mom. Timmy's mom said, "I am sorry, Timmy. Let's go to the park." Timmy said, "I'm sorry, Timmy. I'm sorry, Timmy. I'm sorry, Timmy. I'm sorry, Timmy. I'm sorry for you." Timmy`

### Sampling (max_new_tokens=100)
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 100
- Duration: 0.4473s
- Tokens/sec: 223.5847
- Output:

` named Timmy. Timmy loved to play with his friends. One day, Timmy's friend, Timmy's friend, Timmy went to play with his friends. Timmy and his friends. They played games and Timmy's friends. Timmy's friend he saw a big red birds. Timmy had to try the park. Timmy was sad. Timmy was so happy that he went to the park and said that he looked at the box. Timmy was so excited to see what he picked him. So, Timmy was amazed at`

## Prompt 2

Prompt: `A young boy went into the forest`

### Greedy (max_new_tokens=80)
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Duration: 1.2434s
- Tokens/sec: 64.3397
- Output:

`. He was very happy and he had a big box. He was very happy. He had a big box of the box. He was so happy. He wanted to play with his mom. He asked his mom if he could have a big box. He said, "I'm sorry, I'm sorry, I'm sorry to be careful. I'm sorry to be careful. I'm sorry`

### Sampling (max_new_tokens=100)
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 100
- Duration: 0.3367s
- Tokens/sec: 296.9758
- Output:

`. He asked his mom to go to the world. He told him not. He put it to the kitchen on his mom and started to be happy. He took the big cars and said, "Can I need to see that he go to the rain. You should be friends?" His mom said, "You are you okay?" His mom said, "I'm ready to have to be careful," So John asked. So, his mom and said, "But I'm sorry. I have`

## Prompt 3

Prompt: `One sunny morning, a little girl discovered`

### Greedy (max_new_tokens=80)
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Duration: 0.2662s
- Tokens/sec: 300.5717
- Output:

` a little girl named Lily. She was very excited and she loved to play with her friends. One day, she saw a big tree with her friends. She wanted to play with her friends. She asked her friends, "I want to play with me. I have to play with you. She said, "I'm sorry, Lily. I'm sorry, Lily. I'm sorry, Lily`

### Sampling (max_new_tokens=100)
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 65
- Duration: 0.2168s
- Tokens/sec: 299.7845
- Stopped on EOS: true
- Output:

` a little boy. He wanted to play with his mother. She wanted to play with his mom. So, he heard a big bowl. "Hi, I think you are you need your way!" she said, "Do you like it." So, "Don't have to try the park!" So, Lily.`

## Prompt 4

Prompt: `The rabbit was afraid of the dark because`

### Greedy (max_new_tokens=80)
- Temperature: 1.0
- Top-k: None
- Generated tokens: 80
- Duration: 0.2693s
- Tokens/sec: 297.0604
- Output:

` it was very happy. It was a big, and it was a big, and it was a big, and it was a little girl. She was so happy that she had a big, she had a big smile. She was so happy that she had a big, but it was very happy. She was so happy that she had a big, and she had a big smile. She was`

### Sampling (max_new_tokens=100)
- Temperature: 0.8
- Top-k: 40
- Generated tokens: 100
- Duration: 0.3367s
- Tokens/sec: 297.0115
- Output:

` she would play. One day, she was always happy and she wanted to take them to play. So, her mom told her mom when she picked it and she said, "Lily, I have a lot," they heard that he said, "Sure, I am sorry I'm so brave and you can take our mom. Just that they took him in the floor and said that it. But they were going to a big tree on the tree and she saw a big boat. "Why have`
