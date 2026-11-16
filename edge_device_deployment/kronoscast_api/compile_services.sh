#!/usr/bin/bash

# uv run nuitka \
# 	--standalone \
# 	--remove-output \
# 	--noinclude-default-mode=allow \
# 	--nofollow-import-to=unittest,pydoc,doctest,xml,http.server \
# 	--no-prefer-source-code \
# 	mqtt_service.py
# 
# uv run nuitka \
# 	--standalone \
# 	--remove-output \
# 	--noinclude-default-mode=allow \
# 	--nofollow-import-to=unittest,pydoc,doctest,http.server \
# 	--no-prefer-source-code \
# 	device_registration.py
# 
# uv run nuitka \
# 	--standalone \
# 	--remove-output \
#  	--noinclude-default-mode=allow \
#  	--nofollow-import-to=unittest,pydoc,doctest,xml,http.server \
# 	--no-prefer-source-code \
# 	mpv_service.py

uv run nuitka \
	--standalone \
	--remove-output \
 	--noinclude-default-mode=allow \
 	--nofollow-import-to=unittest,pydoc,doctest,xml,http.server \
	--no-prefer-source-code \
	geolocation_service.py
