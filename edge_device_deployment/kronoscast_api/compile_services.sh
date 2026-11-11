#!/usr/bin/bash

# uv run nuitka \
# 	--standalone \
# 	--onefile \
# 	--remove-output \
# 	--lto=yes \
# 	--noinclude-default-mode=allow \
# 	--nofollow-import-to=unittest,pydoc,doctest,xml,http.server \
# 	--disable-plugin=no-qt \
# 	mqtt_service.py
# 
# uv run nuitka \
# 	--standalone \
# 	--onefile \
# 	--remove-output \
# 	--lto=yes \
# 	--noinclude-default-mode=allow \
# 	--nofollow-import-to=unittest,pydoc,doctest,xml,http.server \
# 	--disable-plugin=no-qt \
# 	device_registration.py

uv run nuitka \
	--standalone \
	--onefile \
	--remove-output \
 	--noinclude-default-mode=allow \
 	--nofollow-import-to=unittest,pydoc,doctest,xml,http.server \
 	--disable-plugin=no-qt \
	mpv_service.py
