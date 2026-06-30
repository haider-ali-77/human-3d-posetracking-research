# import numpy as np
# import cv2
# from scipy.signal import savgol_filter
#
# results = np.load('/home/ahmed/3denv/human_3d/demo/videos/test_vid_3_c_results.npz', allow_pickle=True)['results'][()]
#
#
# cap = cv2.VideoCapture('/home/ahmed/3denv/test_vids_3d/test_vid_3_c.mp4')
#
# if (cap.isOpened() == False):
#     print("Unable to read camera feed")
#
# frame_width = int(cap.get(3))
# frame_height = int(cap.get(4))
#
# out = cv2.VideoWriter('/home/ahmed/3denv/human_3d/demo/videos/ouput.avi', cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'), 10, (frame_width, frame_height))
#
# frame_count = 0
# while (True):
#     ret, frame = cap.read()
#
#     if ret == True:
#         x = results[str(frame_count)][0]['cam'][1]
#         y = results[str(frame_count)][0]['cam'][2]
#
#
#         out.write(frame)
#         frame_count += 1
#
#         # cv2.imshow('frame', frame)
#         #
#         # if cv2.waitKey(1) & 0xFF == ord('q'):
#         #     break
#
#     else:
#         break
# cap.release()
# out.release()
#
# cv2.destroyAllWindows()
#
# capture = cv2.OpenCVCapture(video_file_path)
# video_length = int(capture.cap.get(cv2.CAP_PROP_FRAME_COUNT))
#
# for frame_id in range(video_length):
#     print('Processing video {}/{}'.format(frame_id, video_length))
#     frame = capture.read()
#
#
#
#


########################################################


# print('a')
# def my_filter(x):
#     return savgol_filter(x, 41, 1)


# list = [{'a':1},{'b':2},{'c':3}]
# aa = list[1:]
# bb = list[:-1]
# print(aa)

# a = []
# for i in range(10):
#     aa = np.arange(5)
#     a.append(aa)
# aa = np.stack(a)
# print(aa)

# a = np.expand_dims(np.arange(5), axis=0)
# # b = np.expand_dims(np.arange(5), axis=0)
# print(a.shape)
# c = a
# for i in range(3):
#     c = np.append(c,a,axis=0)
#     # d = np.append(c,b,axis=0)
#
# print(c)
# print(d)

###################################################################################################

# from scipy.spatial import distance as dist
# import numpy as np
#
# a = np.random.uniform(size=(1, 2))
# b = np.random.uniform(size=(1, 2))
# a[0][0] = -0.5
# a[0][1] = -0.02
# b = -b
# print(a, b)
#
# d = dist.cdist(a, b)
# print(d)


#######################################################################
# import numpy as np
# org = np.array([5,6,4])
# track = np.array([6,5,4])

# cc = np.where(org==track)


# import numpy
#
# a = numpy.array([0, 1, 2, 3, 4, 5, 6])
# b = numpy.array([6, 5, 4, 3, 2, 1, 6])
# cc = numpy.where(a==b)

# ind = np.zeros(org.shape, dtype=int)
# for i in range(len(org)):
# 	for j in range(len(track)):
# 		if org[i] == track[j]:
# 			ind[i] = j
# 			break
#
# print(ind)

# print(cc)

import numpy as np

a = np.array([0.1, 0.3])
b = np.array([0.3, 0.1])
cc = []
for i in range(len(a)):
    cc.append(np.where(a[i] == b)[0])
print(np.stack(cc))
