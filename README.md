Run "bash setup.sh", then follow the instructions

requirements.txt is for requirements tracking, any dependency you need to add, add it to requirements.txt and reinstall with .venv/bin/python -m pip install -r requirements.txt 

Please use branchs for your personal development. For example, if my name was dietrich, I would run (after doing my virtual environment setup and all that good stuff) the following command: git checkout -b dietrich/cnn. That will create a branch called "dietrich/cnn" and put me onto it, this way we are not all stepping on each others pushes. 
Speaking of branchs, me might want to all have individual directories in /src/. I will make a directory for everyone to work out of and then you guys can go there and implement your cnn in that directory. requirements should be updated still for when we merge though. 
