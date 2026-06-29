from scipy.spatial import distance as dist
from collections import OrderedDict
import numpy as np
import uuid
import copy
from scipy.spatial.transform import Rotation


class CentroidTracker:
    def __init__(self, maxDisappeared=10):
        # initialize the next unique object ID along with two ordered
        # dictionaries used to keep track of mapping a given object
        # ID to its centroid and number of consecutive frames it has
        # been marked as "disappeared", respectively
        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.deleted_id = []

        # store the number of maximum consecutive frames a given
        # object is allowed to be marked as "disappeared" until we
        # need to deregister the object from tracking
        self.maxDisappeared = maxDisappeared

    def register(self, param):
        # when registering an object we use the next available object
        # ID to store the centroid
        # self.objects[self.nextObjectID] = centroid
        # param['id'] = uuid.uuid1()
        self.objects[self.nextObjectID] = param
        self.objects[self.nextObjectID]["id"] = uuid.uuid1()
        self.disappeared[self.nextObjectID] = 0
        self.objects[self.nextObjectID]['disappeared'] = self.disappeared[self.nextObjectID]
        self.nextObjectID += 1

    # def register(self, centroid):
    # 	# when registering an object we use the next available object
    # 	# ID to store the centroid
    # 	self.objects[self.nextObjectID] = centroid
    # 	# self.objects[self.nextObjectID] = param
    # 	self.disappeared[self.nextObjectID] = 0
    # 	self.nextObjectID += 1

    def deregister(self, objectID):
        # to deregister an object ID we delete the object ID from
        # both of our respective dictionaries
        self.deleted_id.append(self.objects[objectID]["id"])
        del self.objects[objectID]
        del self.disappeared[objectID]

    def update_params(self, params):

        # check to see if the list of input bounding box rectangles
        # is empty
        if len(params) == 0:
            # loop over any existing tracked objects and mark them
            # as disappeared
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1

                # if we have reached a maximum number of consecutive
                # frames where a given object has been marked as
                # missing, deregister it
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)

            # return early as there are no centroids or tracking info
            # to update
            return self.objects

        # initialize an array of input centroids for the current frame
        inputCentroids = np.zeros((len(params), 2))

        # loop over the bounding box rectangles
        for i, param in enumerate(params):
            cX = param["cam"][1].detach().cpu().numpy()
            cY = param["cam"][2].detach().cpu().numpy()
            inputCentroids[i] = (cX, cY)
            params[i].update({"centroid": inputCentroids[i]})

        # if we are currently not tracking any objects take the input
        # centroids and register each of them
        if len(self.objects) == 0:
            for i in range(0, len(inputCentroids)):
                # self.register(inputCentroids[i])#, params[i])
                self.register(params[i])

        # otherwise, are are currently tracking objects so we need to
        # try to match the input centroids to existing object
        # centroids
        else:
            # grab the set of object IDs and corresponding centroids
            objectIDs = list(self.objects.keys())

            # objectCentroids = list(self.objects.values())
            objectCentroids = []
            for i in range(len(self.objects)):
                object_keys = list(self.objects.keys())
                objectCentroids.append(self.objects[object_keys[i]]["centroid"])

            # compute the distance between each pair of object
            # centroids and input centroids, respectively -- our
            # goal will be to match an input centroid to an existing
            # object centroid
            D = dist.cdist(np.array(objectCentroids), inputCentroids)

            # in order to perform this matching we must (1) find the
            # smallest value in each row and then (2) sort the row
            # indexes based on their minimum values so that the row
            # with the smallest value as at the *front* of the index
            # list
            rows = D.min(axis=1).argsort()

            # next, we perform a similar process on the columns by
            # finding the smallest value in each column and then
            # sorting using the previously computed row index list
            cols = D.argmin(axis=1)[rows]

            # in order to determine if we need to update, register,
            # or deregister an object we need to keep track of which
            # of the rows and column indexes we have already examined
            usedRows = set()
            usedCols = set()

            # loop over the combination of the (row, column) index
            # tuples
            for (row, col) in zip(rows, cols):


                # otherwise, grab the object ID for the current row,
                # set its new centroid, and reset the disappeared
                # counter
                objectID = objectIDs[row]

                # if we have already examined either the row or
                # column value before, ignore it
                # val
                if row in usedRows or col in usedCols:
                    # reinitiate the disappered counter if the object is detected again
                    # self.disappeared[objectID] = 0
                    continue

                # self.objects[objectID] = inputCentroids[col]
                # self.objects[objectID] = params[col]
                for param_key in params[0].keys():
                    if param_key is not "id":
                        self.objects[objectID][param_key] = params[col][param_key]
                # self.objects[objectID]["cam"] = params[col]["cam"]
                # self.objects[objectID]["global_orient"] = params[col]["global_orient"]
                # self.objects[objectID]["body_pose"] = params[col]["body_pose"]
                # self.objects[objectID]["betas"] = params[col]["betas"]
                # self.objects[objectID]["centroid"] = params[col]["centroid"]
                # self.objects[objectID]['full_pose'] = params[col]['full_pose']
                temp_object = copy.deepcopy(self.objects)
                # self.objects[objectID]['id'] = temp_object[col]['id']
                self.disappeared[objectID] = 0

                # indicate that we have examined each of the row and
                # column indexes, respectively
                usedRows.add(row)
                usedCols.add(col)

            # compute both the row and column index we have NOT yet
            # examined
            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)

            # in the event that the number of object centroids is
            # equal or greater than the number of input centroids
            # we need to check and see if some of these objects have
            # potentially disappeared
            if D.shape[0] >= D.shape[1]:
                # loop over the unused row indexes
                for row in unusedRows:
                    # grab the object ID for the corresponding row
                    # index and increment the disappeared counter
                    objectID = objectIDs[row]
                    self.disappeared[objectID] += 1
                    self.objects[objectID]['disappeared'] = self.disappeared[objectID]

                    # check to see if the number of consecutive
                    # frames the object has been marked "disappeared"
                    # for warrants deregistering the object
                    if self.disappeared[objectID] > self.maxDisappeared:
                        self.deregister(objectID)

            # otherwise, if the number of input centroids is greater
            # than the number of existing object centroids we need to
            # register each new input centroid as a trackable object
            else:
                for col in unusedCols:
                    # self.register(inputCentroids[col])
                    self.register(params[col])
        return self.objects

    def update(self, params_dict, frame_count, window_size):
        # print(len(params_dict["cam"]), '-=-=-=-=-=-=-==-=-')
        initial_len = len(params_dict["betas"])

        params = []
        self.deleted_id = []
        global_orient = np.empty([len(params_dict["global_orient"]), 3])
        # expose - from rot mat to euler
        for i in range(len(params_dict["cam"])):
            a = {}
            for param_key in params_dict.keys():
                if param_key == "global_orient":
                    global_orient[i][:] = Rotation.from_matrix(
                        params_dict[param_key][i][:]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float16)
                    ).as_euler("xyz")
                    a.update({param_key: global_orient[i][:]})
                elif param_key == 'targets':
                    a.update({param_key: params_dict[param_key][i]})
                elif param_key == 'images':
                    a.update({param_key: params_dict[param_key][i][:]})
                else:
                    a.update({param_key: params_dict[param_key][i][:]})

                # a.update({"global_orient": global_orient[i][:]})
                # a.update({"body_pose": params_dict["body_pose"][i][:]})
                # a.update({"betas": params_dict["betas"][i][:]})
                # a.update({"id": 0})
                # # a.update({'full_pose': params_dict['full_pose'][i][:][:]})
            params.append(a)

        # self.update_params(params)
        # param_length = len(params_dict["cam"])
        # keys = list(self.objects.keys())
        # params_dict = dict.fromkeys(self.objects[keys[0]].keys())
        #
        # objs_len = len(self.objects)
        # params_dict.pop("centroid")
        # for param_key in params_dict.keys():
        #     if param_key == "id":
        #         params_dict["id"] = []
        #     else:
        #         params_dict[param_key] = np.empty(
        #             [initial_len, list(a[param_key].shape)[0]]
        #         )

        # params_dict["cam"] = np.empty([objs_len, 3])
        # params_dict["global_orient"] = np.empty([objs_len, 3])
        # params_dict["body_pose"] = np.empty([objs_len, 69])
        # params_dict["betas"] = np.empty([objs_len, 10])
        # params_dict["id"] = []
        # params_dict.pop('id')

        # params_dict.pop('global_orient')
        # params_dict['full_pose'] = np.empty([objs_len, 216])
        # params_dict["global_orient"] = np.empty([objs_len, 3])

        # if frame_count > window_size:
        self.update_params(params)
        param_length = len(params_dict["cam"])
        keys = list(self.objects.keys())
        objs_len = len(self.objects)

        params_dict = dict.fromkeys(self.objects[keys[0]].keys())
        params_dict.pop("centroid")
        for param_key in params_dict.keys():
            if param_key in ["id", "disappeared", "targets"]:
                params_dict["id"] = []
                params_dict["disappeared"] = []
                params_dict["targets"] = []
            elif param_key == "images":
                params_dict[param_key] = np.empty([objs_len, *a[param_key].shape])
            else:
                params_dict[param_key] = np.empty(
                    [objs_len, list(a[param_key].shape)[0]]
                )

        # for i in range(len(self.objects)):
        i = 0
        for k in range(len(self.objects)):
            for param_key in params_dict.copy():
                if param_key in ["id", "disappeared", "targets"]:
                    params_dict[param_key].append(self.objects[keys[i]][param_key])
                elif param_key == "images":
                    params_dict[param_key][k] = (self.objects[keys[i]][param_key]
                                                 .detach()
                                                 .cpu()
                                                 .numpy()
                                                 .astype(np.float16)
                                                 )
                elif param_key == "global_orient":
                    params_dict[param_key][k] = self.objects[keys[i]][param_key][:]
                elif param_key not in ["deleted_ids", "faces"]:
                    params_dict[param_key][k] = (
                        self.objects[keys[i]][param_key]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float16)
                    )
            params_dict["deleted_ids"] = self.deleted_id
            i += 1
            # params_dict["cam"][i] = (
            #     self.objects[keys[i]]["cam"][:]
            #     .detach()
            #     .cpu()
            #     .numpy()
            #     .astype(np.float16)
            # )
            # # params_dict['global_orient'][i] = self.objects[keys[i]]['global_orient'][:]#.detach().cpu().numpy().astype(np.float16)
            # params_dict["body_pose"][i] = (
            #     self.objects[keys[i]]["body_pose"][:]
            #     .detach()
            #     .cpu()
            #     .numpy()
            #     .astype(np.float16)
            # )
            # params_dict["betas"][i] = (
            #     self.objects[keys[i]]["betas"][:]
            #     .detach()
            #     .cpu()
            #     .numpy()
            #     .astype(np.float16)
            # )
            # params_dict["id"].append(self.objects[keys[i]]["id"])
            # params_dict["global_orient"][i] = self.objects[keys[i]]["global_orient"][:]
            # params_dict.update({'global_orient': self.objects[keys[i]]['global_orient']})
            # params_dict['full_pose'][i] = self.objects[keys[i]]['full_pose'][:].view(216).detach().cpu().numpy().astype(np.float16)

            # device = torch.device('cuda')
            # params_dict['body_pose'] = torch.Tensor(params_dict['body_pose']).to(device=device)
            # params_dict['betas'] = torch.Tensor(params_dict['betas']).to(device=device)
            # params_dict['cam'] = torch.Tensor(params_dict['cam']).to(device=device)
            # params_dict['global_orient'] = torch.Tensor(params_dict['global_orient']).to(device=device)

        # else:
        #     for i in range(initial_len):
        #         for param_key in params_dict:
        #             if param_key == "id":
        #                 params_dict[param_key].append(self.objects[keys[i]][param_key])
        #             elif param_key == "global_orient":
        #                 params_dict[param_key][i] = self.objects[keys[i]][param_key][:]
        #             elif param_key is not "deleted_ids":
        #                 params_dict[param_key][i] = (
        #                     self.objects[keys[i]][param_key]
        #                         .detach()
        #                         .cpu()
        #                         .numpy()
        #                         .astype(np.float16)
        #                 )
        #         params_dict["deleted_ids"] = self.deleted_id
        #     # print(len(params_dict["cam"]), '-=-=-=-=-=-=-==-=-')


        return params_dict, param_length
