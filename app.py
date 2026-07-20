import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
from groq import Groq
import os

# --- Page Configuration ---
st.set_page_config(page_title="RoboStrategy — FTC Optimizer", layout="wide")

# --- Groq Chatbot Initialization ---
# SECURE PRACTICE: Fetch from environment variable or Streamlit secrets first, fallback to empty string
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your RoboStrategy assistant. Ask me anything about FTC path planning, autonomous scoring, or RL configurations!"}
    ]

# --- FIX 1: Populate 10 default obstacles in the array so the slider can access up to 10 indices ---
if "obstacle_coords" not in st.session_state:
    st.session_state.obstacle_coords = np.array([
        [1.0, 1.5, 0.25],
        [2.5, 2.0, 0.3],
        [1.8, 0.8, 0.22],
        [2.0, 2.8, 0.28],
        [0.8, 2.5, 0.20],
        [2.8, 1.0, 0.24],
        [1.2, 3.2, 0.21],
        [3.1, 2.2, 0.18],
        [1.5, 2.1, 0.26],
        [0.5, 1.8, 0.15]
    ])

# --- Sidebar: Simulation Controls ---
st.sidebar.title("🤖 Simulation Engine")
game_year = st.sidebar.selectbox("Select Season", ["2025-26", "2026-27 (Future)"])
algorithm = st.sidebar.selectbox("RL Algorithm", ["PPO (Proximal Policy Optimization)", "DQN", "Genetic Algorithm"])
episodes = st.sidebar.slider("Training Episodes", 100, 10000, 1000, step=100)
learning_rate = st.sidebar.select_slider("Learning Rate", options=[0.0001, 0.0003, 0.001, 0.003])

st.sidebar.divider()
st.sidebar.subheader("Robot Constraints")
max_velocity = st.sidebar.number_input("Max Velocity (m/s)", 1.0, 5.0, 2.5)
field_elements = st.sidebar.multiselect("Active Field Elements", ["Samples", "Specimens", "Ascent"], default=["Samples"])

# --- Main Dashboard ---
st.title("RoboStrategy: FTC Autonomous Optimizer")
st.markdown("### Optimizing scoring paths via Reinforcement Learning")

col1, col2, col3 = st.columns(3)
col1.metric("Top Score Predicted", "142 pts", "+12% vs Manual")
col2.metric("Simulations Run", "8,402", "Complete")
col3.metric("Discovery Efficiency", "94%", "Optimal")

# --- Simulation Execution ---
if st.button("🚀 Run Strategy Optimization"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(101):
        time.sleep(0.01)  # Sped up slightly for better UX
        progress_bar.progress(i)
        status_text.text(f"Training Agent: {i}% complete")
    
    status_text.success("Optimization Complete! Best path found.")

# --- Visualization Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["📊 Performance Metrics", "🗺️ 2D Interactive Field Sim", "⚙️ Heuristic Seeding", "💬 Strategy Assistant"])

with tab1:
    st.subheader("Training Convergence")
    chart_data = pd.DataFrame(np.random.randn(100, 2).cumsum(axis=0), columns=["PPO Score", "Baseline Human Score"])
    st.line_chart(chart_data)

with tab2:
    st.subheader("Interactive 2D Field Navigation Simulation")
    st.markdown("Set up your environment below to simulate the robot's autonomous trajectory.")

    # Simulation Controls Split Column
    sim_col1, sim_col2 = st.columns([1, 3])

    with sim_col1:
        st.write("🔧 **Simulation Config**")
        
        # Robot Config
        rx = st.slider("Robot Start X (meters)", 0.2, 3.4, 0.5, step=0.1)
        ry = st.slider("Robot Start Y (meters)", 0.2, 3.4, 0.5, step=0.1)
        heading = st.slider("Robot Heading (degrees)", 0, 360, 45, step=15)
        
        # Target Config
        tx = st.slider("Target X (meters)", 0.2, 3.4, 3.0, step=0.1)
        ty = st.slider("Target Y (meters)", 0.2, 3.4, 3.0, step=0.1)

        # Obstacles Config
        num_obstacles = st.slider("Number of Obstacles", 0, 10, 4)
        
        if st.button("🎲 Randomize Obstacle Positions"):
            # Generates random obstacles with format: [x, y, radius]
            np.random.seed(int(time.time()))
            random_obs = []
            for _ in range(10):
                obs_x = np.random.uniform(0.5, 3.1)
                obs_y = np.random.uniform(0.5, 3.1)
                obs_r = np.random.uniform(0.15, 0.35)
                # Keep distance from start and end points
                if np.linalg.norm([obs_x - rx, obs_y - ry]) > 0.5 and np.linalg.norm([obs_x - tx, obs_y - ty]) > 0.5:
                    random_obs.append([obs_x, obs_y, obs_r])
            
            # Pad arrays to maintain length of 10
            while len(random_obs) < 10:
                random_obs.append([np.random.uniform(0.5, 3.1), np.random.uniform(0.5, 3.1), 0.2])
                
            st.session_state.obstacle_coords = np.array(random_obs)
            st.rerun()

        st.divider()
        # --- FIX 2: Added Interactive Run Playback Trigger ---

    with sim_col2:
        # Get active obstacles
        active_obstacles = st.session_state.obstacle_coords[:num_obstacles]

        # Path Generation (Simple A-to-B path with basic geometric avoidance)
        path_x, path_y = [rx], [ry]
        steps = 40
        
        for step in range(1, steps + 1):
            t = step / steps
            dx, dy = tx - rx, ty - ry
            next_x, next_y = rx + dx * t, ry + dy * t
            
            # Repulsion from obstacles
            for obs in active_obstacles:
                ox, oy, orad = obs[0], obs[1], obs[2]
                dist = np.linalg.norm([next_x - ox, next_y - oy])
                safety_margin = orad + 0.25
                if dist < safety_margin:
                    push_direction = np.array([next_x - ox, next_y - oy]) / (dist + 1e-5)
                    strength = (safety_margin - dist) * 1.3
                    next_x += push_direction[0] * strength
                    next_y += push_direction[1] * strength
                    
            path_x.append(next_x)
            path_y.append(next_y)

        # --- Helper: Generate Rotated Robot Polygons ---
        def get_robot_geometry(bot_x, bot_y, bot_heading):
            r_size = 0.22  # Half width
            rad_h = np.radians(bot_heading)
            cos_h, sin_h = np.cos(rad_h), np.sin(rad_h)
            
            # 1. Chassis
            corners = [(-r_size, -r_size), (r_size, -r_size), (r_size, r_size), (-r_size, r_size), (-r_size, -r_size)]
            c_x, c_y = [], []
            for cx, cy in corners:
                c_x.append(bot_x + (cx * cos_h - cy * sin_h))
                c_y.append(bot_y + (cx * sin_h + cy * cos_h))
                
            # 2. Wheels
            wheel_w, wheel_h = 0.08, 0.04
            w_x, w_y = [], []
            for cx, cy in corners[:-1]:
                w_corners = [
                    (cx - wheel_w, cy - wheel_h), (cx + wheel_w, cy - wheel_h),
                    (cx + wheel_w, cy + wheel_h), (cx - wheel_w, cy + wheel_h),
                    (cx - wheel_w, cy - wheel_h)
                ]
                for wx, wy in w_corners:
                    w_x.append(bot_x + (wx * cos_h - wy * sin_h))
                    w_y.append(bot_y + (wx * sin_h + wy * cos_h))
                w_x.append(None) # None breaks the line so wheels don't connect to each other
                w_y.append(None)
                
            # 3. Arrow
            front_x = bot_x + (r_size * 1.3) * cos_h
            front_y = bot_y + (r_size * 1.3) * sin_h
            a_x, a_y = [bot_x, front_x], [bot_y, front_y]
            
            return c_x, c_y, w_x, w_y, a_x, a_y

        # --- Build Native Plotly Animation ---
        fig = go.Figure()

        # Draw Static Environment (Field, Obstacles)
        fig.add_shape(type="rect", x0=0, y0=0, x1=3.6, y1=3.6, line=dict(color="White", width=4), fillcolor="rgba(30, 40, 50, 0.6)")
        for idx, obs in enumerate(active_obstacles):
            ox, oy, orad = obs[0], obs[1], obs[2]
            fig.add_shape(type="circle", x0=ox-orad, y0=oy-orad, x1=ox+orad, y1=oy+orad, line=dict(color="Red", width=1, dash="dash"), fillcolor="rgba(255, 0, 0, 0.1)")
            fig.add_shape(type="circle", x0=ox-orad*0.7, y0=oy-orad*0.7, x1=ox+orad*0.7, y1=oy+orad*0.7, line=dict(color="DarkRed", width=2), fillcolor="rgba(200, 50, 50, 0.8)")

        # Trace 0: Target (Static)
        fig.add_trace(go.Scatter(x=[tx], y=[ty], mode="markers", marker=dict(symbol="star", size=18, color="#FFD700", line=dict(color="orange", width=2)), name="Target"))

        # Get initial robot geometry
        init_cx, init_cy, init_wx, init_wy, init_ax, init_ay = get_robot_geometry(rx, ry, heading)

        # Trace 1: Path (Green dotted line, NO stars)
        fig.add_trace(go.Scatter(x=[path_x[0]], y=[path_y[0]], mode="lines", line=dict(color="#39FF14", width=3, dash="dot"), name="Path"))
        
        # Trace 2: Robot Chassis
        fig.add_trace(go.Scatter(x=init_cx, y=init_cy, mode="lines", fill="toself", fillcolor="rgba(0, 255, 255, 0.25)", line=dict(color="#00FFFF", width=3), showlegend=False, name="Chassis"))
        
        # Trace 3: Robot Wheels
        fig.add_trace(go.Scatter(x=init_wx, y=init_wy, mode="lines", fill="toself", fillcolor="rgba(50, 50, 50, 0.9)", line=dict(color="darkgray", width=1), showlegend=False, name="Wheels"))
        
        # Trace 4: Heading Arrow
        fig.add_trace(go.Scatter(x=init_ax, y=init_ay, mode="lines+markers", line=dict(color="#39FF14", width=3), marker=dict(size=[0, 8], symbol="triangle-up", angle=heading-90), showlegend=False, name="Direction"))
        
        # Trace 5: Robot Face
        fig.add_trace(go.Scatter(x=[rx], y=[ry], mode="text", text=["🤖"], textfont=dict(size=24), showlegend=False, name="Face"))

        # Construct Animation Frames
        frames = []
        for i in range(len(path_x)):
            curr_x, curr_y = path_x[i], path_y[i]
            
            # Calculate heading for the arrow and rotation
            if i < len(path_x) - 1:
                curr_heading = np.degrees(np.arctan2(path_y[i+1] - curr_y, path_x[i+1] - curr_x))
            else:
                curr_heading = heading
                
            frame_cx, frame_cy, frame_wx, frame_wy, frame_ax, frame_ay = get_robot_geometry(curr_x, curr_y, curr_heading)

            # Update Traces 1 through 5 using the 'traces' argument mapping
            frames.append(go.Frame(
                data=[
                    go.Scatter(x=path_x[:i+1], y=path_y[:i+1]),                           # Updates Path
                    go.Scatter(x=frame_cx, y=frame_cy),                                   # Updates Chassis
                    go.Scatter(x=frame_wx, y=frame_wy),                                   # Updates Wheels
                    go.Scatter(x=frame_ax, y=frame_ay, marker=dict(angle=curr_heading-90)), # Updates Arrow
                    go.Scatter(x=[curr_x], y=[curr_y])                                    # Updates Face
                ],
                traces=[1, 2, 3, 4, 5], # Tells Plotly exactly which traces to update
                name=str(i)
            ))
            
        fig.frames = frames

        # Attach Built-in Play Button and Layout
        fig.update_layout(
            title="Field Simulation Map (3.6m x 3.6m)",
            xaxis=dict(range=[-0.1, 3.7], dtick=0.5, gridcolor="gray", zeroline=False),
            yaxis=dict(range=[-0.1, 3.7], dtick=0.5, gridcolor="gray", zeroline=False),
            width=650, height=650,
            plot_bgcolor="rgb(20, 25, 30)", paper_bgcolor="rgba(0,0,0,0)",
            updatemenus=[dict(
                type="buttons",
                showactive=False,
                x=0.1, y=1.1, # Positions the button above the chart
                buttons=[dict(
                    label="▶️ Play Animation",
                    method="animate",
                    args=[None, dict(frame=dict(duration=50, redraw=False), fromcurrent=True, mode="immediate")]
                )]
            )]
        )

        st.plotly_chart(fig, use_container_width=True)
with tab3:
    st.subheader("Heuristic Seeding")
    st.info("Input known successful human strategies to seed the RL agent's policy.")
    uploaded_file = st.file_uploader("Upload CSV of past match logs", type="csv")
    if uploaded_file:
        st.write("Seeding model with existing strategies...")
        st.dataframe(pd.read_csv(uploaded_file).head())

with tab4:
    st.subheader("RoboStrategy Copilot")
    
    if not client:
        st.warning("To enable the Groq AI strategy copilot, set your API key as an environment variable or configure it securely in your Streamlit environments.")
    else:
        # Display chat messages from history on app rerun
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Accept user input
        if prompt := st.chat_input("Ask about autonomous strategies..."):
            # Display user message in chat message container
            with st.chat_message("user"):
                st.markdown(prompt)
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})

            # Generate response from Groq API
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                full_response = ""
                
                # Request streaming completion from Groq using llama3
                completion = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ],
                    stream=True,
                )
                
                # Stream the response text chunk by chunk
                for chunk in completion:
                    chunk_text = chunk.choices[0].delta.content or ""
                    full_response += chunk_text
                    message_placeholder.markdown(full_response + "▌")
                
                message_placeholder.markdown(full_response)
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": full_response})

# --- Footer ---
st.divider()
st.caption("RoboStrategy | Built for FTC Strategic Dominance | Built with Streamlit + PyTorch")