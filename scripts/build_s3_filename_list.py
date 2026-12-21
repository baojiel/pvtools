import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils"))
import pvtoolslib

# Build the s3 filename database and save to file.
pvtoolslib.build_s3_filename_list()

filedata = pvtoolslib.get_s3_filename_df()

print(filedata)