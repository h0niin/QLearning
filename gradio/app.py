from replay import clear_agent, evaluate_agent
from training import train_agent

import spaces
import gradio as gr


@spaces.GPU(duration=1)
def zerogpu_placeholder():
    pass

def update_maze_reward_visibility(env_name):
    return gr.update(visible=env_name == "Maze")


with gr.Blocks(title="Q-Learning Playground") as demo:
    gr.Button(visible=False).click(
        fn=zerogpu_placeholder,
        inputs=[],
        outputs=[],
        api_name=False,
    )

    gr.Markdown(
        """
        # Q-Learning Playground

        tweak -> train -> evaluate -> watch a replay
        """
    )

    trained_agent = gr.State(value=None)

    env_name = gr.Dropdown(
        choices=["Maze", "Taxi", "FrozenLake"],
        value="Maze",
        label="environment",
    )

    with gr.Accordion("settings", open=False):
        with gr.Row():
            num_episodes = gr.Slider(
                minimum=0,
                maximum=10000,
                value=5000,
                step=100,
                label="training episodes",
            )

            max_steps = gr.Slider(
                minimum=10,
                maximum=300,
                value=100,
                step=10,
                label="max steps per episode",
            )

            eval_episodes = gr.Slider(
                minimum=5,
                maximum=100,
                value=30,
                step=5,
                label="evaluation episodes",
            )

        seed = gr.Slider(
            minimum=0,
            maximum=10000,
            value=67,
            step=1,
            label="random seed",
        )

    with gr.Accordion("hyperparameters", open=False), gr.Row():
        learning_rate = gr.Slider(
            minimum=0.01,
            maximum=1.0,
            value=0.9,
            step=0.01,
            label="learning rate (alpha)",
        )

        discount_factor = gr.Slider(
            minimum=0.0,
            maximum=1.0,
            value=0.95,
            step=0.01,
            label="discount factor (gamma)",
        )

        epsilon_decay = gr.Slider(
            minimum=0.9,
            maximum=0.9999,
            value=0.9995,
            step=0.0001,
            label="epsilon decay",
        )

    with gr.Accordion("maze reward settings", open=False) as maze_reward_accordion, gr.Row():
        step_reward = gr.Slider(
            minimum=-10,
            maximum=0,
            value=-1,
            step=1,
            label="movement reward",
        )

        collision_reward = gr.Slider(
            minimum=-20,
            maximum=0,
            value=-5,
            step=1,
            label="collision reward",
        )

        goal_reward = gr.Slider(
            minimum=1,
            maximum=100,
            value=20,
            step=1,
            label="goal reward",
        )

    with gr.Row():
        train_button = gr.Button("train", variant="primary")
        evaluate_button = gr.Button("evaluate & generate replay", variant="primary")
        clear_button = gr.Button("clear training", variant="secondary")

    replay_video = gr.Video(
        label="best episode replay",
        autoplay=False,
        interactive=False,
        height=360,
    )

    with gr.Row():
        training_output = gr.Textbox(
            label="training results",
            lines=9,
            interactive=False,
        )

        evaluation_output = gr.Textbox(
            label="evaluation results",
            lines=11,
            interactive=False,
        )

    train_inputs = [
        env_name,
        num_episodes,
        max_steps,
        learning_rate,
        discount_factor,
        epsilon_decay,
        seed,
        step_reward,
        collision_reward,
        goal_reward,
    ]

    evaluate_inputs = [
        env_name,
        num_episodes,
        eval_episodes,
        max_steps,
        learning_rate,
        discount_factor,
        epsilon_decay,
        seed,
        step_reward,
        collision_reward,
        goal_reward,
        trained_agent,
    ]

    env_name.change(
        fn=update_maze_reward_visibility,
        inputs=env_name,
        outputs=maze_reward_accordion,
    )

    train_button.click(
        fn=train_agent,
        inputs=train_inputs,
        outputs=[
            trained_agent,
            training_output,
            evaluation_output,
            replay_video,
        ],
    )

    evaluate_button.click(
        fn=evaluate_agent,
        inputs=evaluate_inputs,
        outputs=[evaluation_output, replay_video],
    )

    clear_button.click(
        fn=clear_agent,
        inputs=[],
        outputs=[
            trained_agent,
            training_output,
            evaluation_output,
            replay_video,
        ],
    )


if __name__ == "__main__":
    demo.queue().launch(theme=gr.themes.Soft())
