"""Custom CSS injected into the Streamlit page."""

CSS = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stButton button {width: 100%; border-radius: 8px; font-weight: bold;
                      background-color: #4CAF50; color: white; border: none;}
    .stButton button:hover {background-color: #45a049; color: white;}
    .big-font {font-size:56px !important; font-weight: 800; color: #00ff9d; margin: 0px; line-height: 1.1;}
    .big-font .logo-icon {font-size: 1.3em; vertical-align: middle;}
    .st-key-profile_circle_btn button {
        border-radius: 50% !important; width: 50px !important; height: 50px !important;
        font-size: 22px !important; background-color: #1e2124 !important;
        border: 2px solid #00ff9d !important; color: white !important; padding: 0 !important;
    }
    .st-key-profile_circle_btn button:hover {background-color: #00ff9d !important; color: black !important;}
    .news-box {background-color: #1e2124; padding: 15px; border-radius: 8px;
               margin-bottom: 10px; border-left: 5px solid gray;}
    .news-box.positive { border-left-color: #00ff9d; }
    .news-box.negative { border-left-color: #ff4d4d; }
    .disclaimer {color:#a0a0a0; font-size:12px; text-align:center; margin-top:25px;}
    </style>
    """
