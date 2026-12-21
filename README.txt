Happy Birthday Ruby
===================

A procedurally generated 3D bouquet made entirely of small coloured text
characters, built by a blue morpho butterfly, with a short music clip.


1. Add the music (once)
-----------------------
Put the song file in the "assets" folder next to RubyBirthday.py, for example:

    assets\Conspiracy (Instrumental).mp3

MP3, WAV, OGG and FLAC all work. If there are several audio files, the one
with "conspiracy" in its name is used. Only the first 13 seconds are played,
with a light cassette-style treatment, starting when the bouquet is finished.
Without a music file the animation still runs, silently, and the waveform
stays flat.


2. Start it
-----------
Double-click StartBirthday.bat.

The first start installs the Python packages it needs (numpy, Pillow,
pygame-ce, moderngl), which takes about a minute and needs internet.
Python 3.10 or newer must be installed (python.org, with "Add python.exe to
PATH" ticked). The animation opens fullscreen.

On a slower laptop (choppy movement), double-click StartBirthday_Lite.bat
instead: it uses fewer, slightly larger characters and lighter smoothing.

To start it in a window instead, open a terminal in this folder and run:

    StartBirthday.bat --windowed


3. Keys
-------
    Space   replay from the beginning
    M       mute / unmute
    P       pause / resume
    F11     switch between fullscreen and window
    Esc     quit


4. Timeline
-----------
    0 - 12 s    the butterfly forms, then builds the bouquet (no sound)
    12 - 25 s   music clip plays, greeting types in
    after       silent, the bouquet keeps turning with the butterfly resting on it


5. Make an MP4 video (optional)
-------------------------------
    py -3 -m pip install imageio-ffmpeg
    py -3 RubyBirthday.py --render birthday.mp4

Renders 34 seconds at 1920x1080, 60 fps, with the music if it is in assets.
Options: --seconds 40  --size 2560x1440  --fps-out 30


Files
-----
    RubyBirthday.py     the whole application
    StartBirthday.bat   launcher
    requirements.txt    Python packages
    assets\             put the music file here
